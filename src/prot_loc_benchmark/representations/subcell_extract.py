#!/usr/bin/env python3
"""Exact-coverage FP32 extraction from explicit v2-selected OR matching frozen weights.

Writes canonical metadata directly, never an inner join to historical CP features.
Output must be new. Both modes use the same six-batch preflight and image pipeline.

Ported from the September frozen/fine-tuned extraction source (subcell-training
``d0c61f03``; ``code_sha256`` 1f2a7f17...). The only behavioural change is the
frozen-only ``--channels`` option (rebuttal #4 plan 3): ``bg`` = DNA,GFP and
``rbg`` = AGP,DNA,GFP in SubCellPortable R/Y/B/G order. Channels are selected from
the four loaded crop channels *before* the unchanged rescale/crop/joint per-cell
min-max, as SubCellPortable stacks only the model's channels before
``min_max_standardize``. ``rybg`` (default) takes no selection step at all, so the
four-channel path is the original code path.

Rebuttal #36 (sdcK Q3) adds the frozen-only ``--normalization plate-fixed`` option with a
``--scale-table`` from analyses/fixed_scale/compute_plate_scales.py: after the unchanged
channel selection, rescale and crop, each channel is mapped with its plate's fixed
reference-cell percentiles, clip((x - lo) / (hi - lo), 0, 1), instead of the joint
per-cell min-max. The default (``cell-minmax``) leaves the code path and receipts as before.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import torch
from models.get_models import get_model_dict

from prot_loc_benchmark import provenance
from prot_loc_benchmark.config import (ALL_PUBLIC_BATCHES, SUBCELL_EMBED_DIM, BATCH_CONTROLS, CPC_GENE_ALLELES,
                                       SUBCELL_CHANNEL_CONFIGS)
from prot_loc_benchmark.preprocessing.annotate import annotate_controls
from prot_loc_benchmark.representations.subcell_io import SUBCELL_REQUIRED_META_COLS
from prot_loc_benchmark.preprocessing.subcell import FixedScaleSubCellPreprocessor, SubCellPreprocessor
from prot_loc_benchmark.representations.subcell_allele_data import MisLocusSubCellDataset
from prot_loc_benchmark.representations.subcell_manifest import load_preflight, save_json, sha256
from prot_loc_benchmark.representations.subcell_protocol import model_config, PROTOCOL
from prot_loc_benchmark.representations.subcell_training import load_pretrained_weights
from prot_loc_benchmark.provenance import capture_source, invocation
from prot_loc_benchmark.representations.subcell_run import runtime_info, verify_selection

# Order of the image tensor produced by MisLocusSubCellDataset (SUBCELL_CHANNEL_FILES).
LOADED_CHANNELS = ('agp', 'mito', 'dna', 'gfp')
CHANNEL_LABELS = {'agp': 'AGP', 'mito': 'Mito', 'dna': 'DNA', 'gfp': 'GFP'}


def channel_indices(channels):
    """Positions of a SubCellPortable channel config in the loaded AGP,Mito,DNA,GFP tensor.

    Returns None for the full four-channel config: no selection step is applied.
    """
    names = SUBCELL_CHANNEL_CONFIGS[channels]
    if tuple(names) == LOADED_CHANNELS:
        return None
    return [LOADED_CHANNELS.index(name) for name in names]


def select_channels(images, channels):
    indices = channel_indices(channels)
    return images if indices is None else images[:, indices]


def preprocessing_label(channels, normalization='cell-minmax', table=None):
    names = ','.join(CHANNEL_LABELS[c] for c in SUBCELL_CHANNEL_CONFIGS[channels])
    if normalization == 'cell-minmax':
        return f'{names};128->955->[253:701];joint-minmax-1e-6'
    return (f"{names};128->955->[253:701];plate-fixed-p{table['low_percent']:g}-p{table['high_percent']:g}"
            f"-{table['reference'].split()[0]}-clip01")


def plate_scale_arrays(table, channels):
    """{plate: (lo, hi)} float32 arrays in the order of the selected channel config."""
    order = table['channels_order']
    if tuple(order) != LOADED_CHANNELS:
        raise ValueError('Scale table channel order must match the loaded crop order')
    names = SUBCELL_CHANNEL_CONFIGS[channels]
    return {plate: (np.array([entry['channels'][n]['lo'] for n in names], dtype=np.float32),
                    np.array([entry['channels'][n]['hi'] for n in names], dtype=np.float32))
            for plate, entry in table['plates'].items()}


class InferenceWrapper:
    def __init__(self, family, state, device, num_channels=4):
        config = model_config(family, num_channels)
        config = {k: v for k, v in config.items() if k in ('mae_model', 'vit_model', 'pool_model', 'pl_args')}
        components = get_model_dict(config)
        self.encoder = components.get('encoder', components.get('vit_model')).eval().to(device)
        self.pool_model = components['pool_model'].eval().to(device)
        self.family = family
        if state is not None:
            for name in ('encoder', 'pool_model'):
                getattr(self, name).load_state_dict({k[len(name)+1:]: v for k, v in state.items()
                                                    if k.startswith(name + '.')}, strict=True)

    @torch.inference_mode()
    def extract(self, images):
        kwargs = {'mask_ratio': 0., 'object_mask': None} if self.family == 'mae' else {}
        encoded = self.encoder(images, output_attentions=False, **kwargs)
        pooled, _ = self.pool_model(encoded.last_hidden_state)
        result = pooled.cpu().numpy()
        if result.dtype != np.float32 or result.shape != (len(images), SUBCELL_EMBED_DIM) or not np.isfinite(result).all():
            raise ValueError('Invalid 1536-D FP32 embedding')
        return result


def main(*, frozen=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preflight', required=True, type=Path)
    parser.set_defaults(checkpoint=None, frozen_weights=None, weights_sha256=None, selection=None, channels='rybg',
                        normalization='cell-minmax', scale_table=None, scale_table_sha256=None)
    if frozen:
        parser.add_argument('--frozen-weights', type=Path, required=True, help='Matched HPA encoder/pool')
        parser.add_argument('--weights-sha256', required=True)
        parser.add_argument('--channels', choices=sorted(SUBCELL_CHANNEL_CONFIGS), default='rybg',
                            help='SubCellPortable channel config of the frozen weights (default: four-channel rybg)')
        parser.add_argument('--normalization', choices=['cell-minmax', 'plate-fixed'], default='cell-minmax',
                            help='cell-minmax: SubCellPortable joint per-cell min-max (default); '
                                 'plate-fixed: fixed per-plate, per-channel scale from --scale-table (#36)')
        parser.add_argument('--scale-table', type=Path, help='compute_plate_scales.py output (plate-fixed only)')
        parser.add_argument('--scale-table-sha256', help='Expected sha256 of --scale-table')
    else:
        parser.add_argument('--checkpoint', type=Path, required=True, help='Explicit trusted local best_model_ap.ckpt')
        parser.add_argument('--selection', type=Path, help='Archived selection.json if the original run was relocated')
    parser.add_argument('--family', choices=['mae', 'vit'], required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--split', choices=['train', 'val', 'test', 'all'], default='test')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--provenance-log', type=Path, help='External shared ledger; never inside an export/input')
    parser.add_argument('--crop-verification', type=Path, help='Saved successful 01 verify JSON, bound to this cohort')
    parser.add_argument('--pilot-cells-per-split', type=int,
                        help='Diagnostic only: first N cells per batch/split; writes pilot.json, NOT extraction.json')
    args = parser.parse_args()
    if args.batch_size < 1 or (args.pilot_cells_per_split is not None and args.pilot_cells_per_split < 1):
        parser.error('Batch size and pilot cell limit must be positive')
    if (args.normalization == 'plate-fixed') != bool(args.scale_table and args.scale_table_sha256):
        parser.error('--scale-table and --scale-table-sha256 are required with, and only with, plate-fixed')
    table = None
    if args.scale_table:
        if sha256(args.scale_table) != args.scale_table_sha256:
            raise ValueError('Scale table checksum mismatch')
        table = json.loads(args.scale_table.read_text())
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError(f'Export output must be new: {args.output}')
    started = time.perf_counter()
    frame, classes, _, evidence = load_preflight(args.preflight)
    protected = [Path(evidence[k]).resolve() for k in ('release_root', 'crops_root')] + [args.preflight.resolve()]
    if args.checkpoint:
        protected.append(args.checkpoint.resolve().parent.parent)
    if any(args.output.is_relative_to(p) for p in protected):
        raise ValueError('Embedding output is inside a protected input directory')
    if args.provenance_log:
        ledger = args.provenance_log.resolve()
        if any(ledger.is_relative_to(p) for p in [*protected, args.output]):
            raise ValueError('Provenance log is inside a protected input/export directory')
        provenance.PROVENANCE_LOG = ledger
    binding = {'protocol': PROTOCOL, 'family': args.family, 'data': evidence, 'precision': 'float32',
               'artifact_kind': 'diagnostic_embeddings' if args.pilot_cells_per_split else 'raw_embeddings',
               'pilot_cells_per_split': args.pilot_cells_per_split, 'batch_size': args.batch_size,
               'provenance_log': str(provenance.PROVENANCE_LOG),
               'split': args.split, 'preprocessing': preprocessing_label(args.channels, args.normalization, table)}
    if args.channels != 'rybg':
        # Only non-default configs carry the extra key, so four-channel receipts keep their schema.
        binding['channel_config'] = {'name': args.channels, 'channels': SUBCELL_CHANNEL_CONFIGS[args.channels]}
    if table is not None:
        # Only plate-fixed exports carry the key, so per-cell receipts keep their schema.
        binding['normalization'] = {'name': args.normalization, 'scale_table_sha256': args.scale_table_sha256,
                                    'low_percent': table['low_percent'], 'high_percent': table['high_percent'],
                                    'reference': table['reference'], 'sampling': table['sampling'],
                                    'transform': table['transform']}
    if args.crop_verification:
        verified = json.loads(args.crop_verification.read_text())
        if (verified['extraction_sha256'] != evidence['extraction_sha256']
                or Path(verified['crops_root']).resolve() != Path(evidence['crops_root']).resolve()
                or verified['revision'] != evidence['release']['revision'] or verified['files_verified'] <= 0):
            raise ValueError('Crop verification does not match the cohort')
        binding['crop_verification_sha256'] = sha256(args.crop_verification)
    state = None
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
        identity = checkpoint.get('allele_v2', {}).get('identity', {})
        if (identity.get('data') != evidence or identity.get('config', {}).get('family') != args.family
                or identity.get('kind') != 'production'):
            raise ValueError('Checkpoint is not a matching production allele-v2 run')
        selection = verify_selection(args.checkpoint, checkpoint, args.selection)
        state = checkpoint['state_dict']
        binding.update(checkpoint_sha256=selection['sha256'], training=identity, selection=selection,
                       selected_pass=selection['pass'])
    elif not args.weights_sha256:
        parser.error('--weights-sha256 is required for frozen extraction')
    torch.set_float32_matmul_precision('high')
    device = torch.device(args.device)
    wrapper = InferenceWrapper(args.family, state, device, len(SUBCELL_CHANNEL_CONFIGS[args.channels]))
    if args.frozen_weights:
        load_pretrained_weights(SimpleNamespace(encoder=wrapper.encoder, pool_model=wrapper.pool_model),
                                args.frozen_weights, args.weights_sha256)
        binding['frozen_sha256'] = args.weights_sha256
    del state
    if args.checkpoint:
        del checkpoint
    if args.split != 'all':
        frame = frame.loc[frame.split == args.split]
    if args.pilot_cells_per_split:
        frame = frame.groupby(['batch_id', 'split'], sort=False).head(args.pilot_cells_per_split)
    inputs = [args.preflight / name for name in ('preflight.json', 'manifest.parquet', 'class_index.json',
                                                'validation_ids.json')] + [args.checkpoint or args.frozen_weights]
    if args.checkpoint:
        inputs.append(args.selection or Path(identity['config']['output']) / 'selection.json')
    if args.crop_verification:
        inputs.append(args.crop_verification)
    if args.scale_table:
        inputs.append(args.scale_table)
    binding['input_sha256'] = {str(p.resolve()): sha256(p) for p in inputs}
    args.output.mkdir(parents=True, exist_ok=False)
    capture_source(args.output)
    binding.update(invocation=invocation(args.output), runtime=runtime_info(),
                   source_archive_sha256=sha256(args.output / 'source.tar.gz'))
    preprocess = SubCellPreprocessor()
    if table is not None:
        preprocess = FixedScaleSubCellPreprocessor()
        scales = plate_scale_arrays(table, args.channels)
        missing = set(frame.Metadata_Plate) - set(scales)
        if missing:
            raise ValueError(f'Scale table lacks plates: {sorted(missing)[:5]}')
        clipping = {}  # plate -> [cells, pixels per channel, low counts, high counts]
    outputs, constant_cells = {}, []
    with torch.inference_mode():
        for batch in ALL_PUBLIC_BATCHES:
            cells = frame.loc[frame.batch_id == batch]
            if cells.empty:
                raise ValueError(f'No eligible cells for required batch {batch}')
            dataset = MisLocusSubCellDataset(cells, classes)
            features = np.empty((len(cells), SUBCELL_EMBED_DIM), dtype=np.float32)
            indices = cells.index.to_numpy()
            for start in range(0, len(cells), args.batch_size):
                chunk = indices[start:start + args.batch_size]
                images = torch.stack([dataset[int(i)]['image'] for i in chunk]).to(device)
                if table is None:
                    prepared = preprocess(select_channels(images, args.channels))
                else:
                    plates = cells.loc[chunk, 'Metadata_Plate'].to_numpy()
                    lo = torch.from_numpy(np.stack([scales[p][0] for p in plates])).to(device)
                    hi = torch.from_numpy(np.stack([scales[p][1] for p in plates])).to(device)
                    prepared, low, high = preprocess(select_channels(images, args.channels), lo, hi)
                    low, high = low.cpu().numpy(), high.cpu().numpy()
                    for k, plate in enumerate(plates):
                        entry = clipping.setdefault(plate, [0, 0, np.zeros(low.shape[1], np.int64),
                                                            np.zeros(low.shape[1], np.int64)])
                        entry[0] += 1
                        entry[1] += prepared.shape[2] * prepared.shape[3]
                        entry[2] += low[k]
                        entry[3] += high[k]
                constant = (prepared.amax((1, 2, 3)) == prepared.amin((1, 2, 3))).cpu().numpy()
                constant_cells.extend(cells.loc[chunk[constant], 'cell_id'].tolist())
                features[start:start + len(chunk)] = wrapper.extract(prepared)
                done = start + len(chunk)
                if start // 4096 != done // 4096 or done == len(cells):
                    print(f'{batch}: {done}/{len(cells)} cells inferred', flush=True)
            # Already joined and coverage-checked at preflight. Do not join/filter again.
            metadata = cells[[c for c in cells if c.startswith('Metadata_')] + ['cell_id', 'batch_id']].reset_index(drop=True)
            metadata['Metadata_Split'] = cells.split.to_numpy()
            metadata['Metadata_well_position'] = metadata.Metadata_Well
            metadata = metadata.rename(columns={'cell_id': 'Metadata_BatchQualifiedCellID', 'batch_id': 'Metadata_Batch'})
            controls = BATCH_CONTROLS[batch]
            metadata = annotate_controls(pl.from_pandas(metadata).lazy(), tc=controls['TC'], nc=controls['NC'],
                                         pc=controls['PC'], cpc_gene_alleles=CPC_GENE_ALLELES).collect().to_pandas()
            if set(SUBCELL_REQUIRED_META_COLS) - set(metadata):
                raise ValueError('Missing required downstream metadata')
            embedding = pd.DataFrame(features, columns=[f'SubCell_{i}' for i in range(SUBCELL_EMBED_DIM)])
            result = pd.concat([metadata, embedding], axis=1)
            if (len(result) != len(cells) or result.Metadata_BatchQualifiedCellID.duplicated().any()
                    or set(result.Metadata_BatchQualifiedCellID) != set(cells.cell_id)):
                raise ValueError('Export cell coverage mismatch')
            destination = args.output / batch / 'embeddings.parquet'
            destination.parent.mkdir()
            result.to_parquet(destination, index=False)
            outputs[batch] = {'cells': len(result), 'sha256': sha256(destination),
                              'split_counts': cells.groupby('split').size().to_dict(),
                              'ordered_cell_ids_sha256': hashlib.sha256(
                                  ''.join(cell + '\n' for cell in cells.cell_id).encode()).hexdigest()}
            print(f'{batch}: {len(result)} embeddings', flush=True)
    if table is not None:
        names = SUBCELL_CHANNEL_CONFIGS[args.channels]
        binding['clipping'] = {
            plate: {'cells': n, 'pixels_per_channel': px,
                    'fraction_clipped_low': {c: float(lo_[i]) / px for i, c in enumerate(names)},
                    'fraction_clipped_high': {c: float(hi_[i]) / px for i, c in enumerate(names)}}
            for plate, (n, px, lo_, hi_) in sorted(clipping.items())}
    binding.update(outputs=outputs, constant_cell_ids=constant_cells, duration_seconds=time.perf_counter() - started,
                   feature_columns=[f'SubCell_{i}' for i in range(SUBCELL_EMBED_DIM)], status='complete')
    if (binding['input_sha256'] != {str(p.resolve()): sha256(p) for p in inputs}
            or binding['invocation']['code_sha256'] != provenance.code_fingerprint()):
        raise ValueError('Extraction inputs/source changed during the run')
    if device.type == 'cuda':
        binding['gpu'] = {'name': torch.cuda.get_device_name(device),
                          'capability': torch.cuda.get_device_capability(device),
                          'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                          'peak_allocated_bytes': torch.cuda.max_memory_allocated(device)}
    provenance.record([args.output], input_paths=inputs, duration_seconds=binding['duration_seconds'])
    # Only this last atomic publication makes an export eligible for consumers.
    save_json(args.output / ('pilot.json' if args.pilot_cells_per_split else 'extraction.json'), binding)
