#!/usr/bin/env python3
"""Fixed per-plate, per-channel intensity scale for frozen SubCell (rebuttal #36, sdcK Q3).

Pre-declared in evidence/issue-36/SPEC.md. For every plate of the canonical v2 preflight:

* reference cells = the plate's ``disease_wt`` cells (all splits);
* sample = the ``--cells-per-plate`` reference cells with the smallest sha256(cell_id)
  (all of them if the plate has fewer): deterministic, order-free and spread over wells;
* every native 128 x 128 uint16 crop pixel of the sampled cells is added to an exact
  65,536-bin histogram per channel (AGP, Mito, DNA, GFP);
* ``lo`` / ``hi`` = inverted-CDF quantiles at ``--low`` / ``--high`` percent (the smallest
  intensity whose cumulative fraction reaches the level).

The extractor then maps x -> clip((x - lo) / (hi - lo), 0, 1) per channel for every cell on
the plate. The output JSON is the only input the extractor reads; its sha256 is bound into
the export receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CHANNELS = ('agp', 'mito', 'dna', 'gfp')  # loaded order of MisLocusSubCellDataset (SUBCELL_CHANNEL_FILES)
COLUMNS = ['cell_id', 'batch_id', 'Metadata_Plate', 'Metadata_node_type', 'base_path', 'cell_idx']


def cell_hash(cell_id: str) -> str:
    return hashlib.sha256(cell_id.encode()).hexdigest()


def select_reference_cells(frame: pd.DataFrame, per_plate: int) -> pd.DataFrame:
    """Deterministic reference sample: smallest sha256(cell_id) disease_wt cells per plate."""
    wt = frame.loc[frame.Metadata_node_type == 'disease_wt', COLUMNS].copy()
    wt['hash'] = wt.cell_id.map(cell_hash)
    wt = wt.sort_values(['Metadata_Plate', 'hash'], kind='stable')
    return wt.groupby('Metadata_Plate', sort=True).head(per_plate).reset_index(drop=True)


def inverted_cdf_quantile(histogram: np.ndarray, percent: float) -> int:
    """Smallest value v with cumulative count(v) >= percent/100 * total (numpy 'inverted_cdf')."""
    cumulative = np.cumsum(histogram, dtype=np.int64)
    target = percent / 100.0 * cumulative[-1]
    return int(np.searchsorted(cumulative, target, side='left'))


def plate_histograms(cells: pd.DataFrame) -> np.ndarray:
    hist = np.zeros((len(CHANNELS), 65536), dtype=np.int64)
    for base, group in cells.groupby('base_path', sort=True):
        rows = np.sort(group.cell_idx.to_numpy())
        for c, name in enumerate(CHANNELS):
            array = np.load(Path(base) / f'{name}.npy', mmap_mode='r', allow_pickle=False)
            if array.dtype != np.uint16 or array.shape[1:] != (128, 128):
                raise ValueError(f'Invalid crop array {base}/{name}.npy')
            hist[c] += np.bincount(np.asarray(array[rows]).ravel(), minlength=65536)
    return hist


def _plate_job(args):
    plate, cells, low, high = args
    hist = plate_histograms(cells)
    pixels = int(hist[0].sum())
    scale = {}
    for c, name in enumerate(CHANNELS):
        lo, hi = inverted_cdf_quantile(hist[c], low), inverted_cdf_quantile(hist[c], high)
        if hi <= lo:
            raise ValueError(f'Degenerate scale for {plate} {name}: lo={lo} hi={hi}')
        values = np.arange(65536)
        scale[name] = {'lo': lo, 'hi': hi,
                       'fraction_below_lo': float(hist[c][values < lo].sum() / pixels),
                       'fraction_above_hi': float(hist[c][values > hi].sum() / pixels),
                       'median': inverted_cdf_quantile(hist[c], 50.0),
                       'p1': inverted_cdf_quantile(hist[c], 1.0), 'p99': inverted_cdf_quantile(hist[c], 99.0)}
    return plate, {'batch': cells.batch_id.iloc[0], 'reference_cells_sampled': len(cells),
                   'pixels_per_channel': pixels,
                   'sample_cell_ids_sha256': hashlib.sha256(''.join(c + '\n' for c in cells.cell_id).encode()).hexdigest(),
                   'channels': scale}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preflight', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--cells-per-plate', type=int, default=1024)
    ap.add_argument('--low', type=float, default=0.1)
    ap.add_argument('--high', type=float, default=99.9)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    manifest = a.preflight / 'manifest.parquet'
    frame = pd.read_parquet(manifest, columns=COLUMNS)
    if frame.groupby('Metadata_Plate').batch_id.nunique().max() != 1:
        raise ValueError('A plate spans several batches')
    sample = select_reference_cells(frame, a.cells_per_plate)
    plates = sorted(frame.Metadata_Plate.unique())
    if sorted(sample.Metadata_Plate.unique()) != plates:
        raise ValueError('A plate has no disease_wt reference cells')
    jobs = [(p, g.drop(columns='hash'), a.low, a.high) for p, g in sample.groupby('Metadata_Plate', sort=True)]
    with ProcessPoolExecutor(a.workers) as pool:
        result = dict(pool.map(_plate_job, jobs))
    with manifest.open('rb') as s:
        manifest_sha = hashlib.file_digest(s, 'sha256').hexdigest()
    table = {'schema': 'mislocus-subcell-plate-fixed-scale-v1', 'issue': 'the analysis repository#36',
             'channels_order': list(CHANNELS), 'low_percent': a.low, 'high_percent': a.high,
             'quantile_method': 'inverted_cdf on exact uint16 histograms of native 128x128 crop pixels',
             'reference': 'disease_wt cells of the plate (all splits)',
             'sampling': f'per plate, the {a.cells_per_plate} disease_wt cells with the smallest sha256(cell_id) '
                         '(all if fewer)',
             'transform': 'x -> clip((x - lo) / (hi - lo), 0, 1) per channel, after the unchanged rescale/crop',
             'preflight_manifest_sha256': manifest_sha, 'plates': result}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(table, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'plates': len(result), 'min_sampled': min(v['reference_cells_sampled'] for v in result.values())}))


if __name__ == '__main__':
    main()
