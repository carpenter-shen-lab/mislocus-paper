"""Full-size pretrained parity/repeatability check; inference only, no crop cohort.

PYTHONPATH=src:vendor/subcell_embed:vendor/subcellportable python \
  tests/subcell_frozen_parity.py --weights-root /path/to/weights/<channels> --channels <channels> \
  --mae-sha256 <sha> --vit-sha256 <sha> --device cuda:0 --output /tmp/frozen-parity.json

Ported from the September four-channel job (subcell-training ``d0c61f03``). For every
channel config it runs the original check (extractor encoder/pool vs SubCellPortable
modules carrying the same state, atol=rtol=1e-4, exact repeat) and, for rebuttal #4
plan 3, an independent SubCellPortable reference that shares nothing with the
extractor's channel handling or weight loading:

* channels are read straight from the per-gene ``<channel>.npy`` crops in the order
  of the vendored ``models/<channels>/<model>/model_config.yaml`` slot letters
  (r=AGP, y=Mito, b=DNA, g=GFP) and stacked as SubCellPortable's ``run_model`` does;
* geometry is the same physical-scale rescale/centre crop, then SubCellPortable's
  ``inference.min_max_standardize``;
* weights are loaded by SubCellPortable's own ``ViTPoolClassifier.load_model_dict``
  from ``encoder.pth`` into a model built from that yaml.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import ViTConfig
from vit_model import ViTInferenceModel, GatedAttentionPooler, ViTPoolClassifier

from prot_loc_benchmark.config import REPO_ROOT, SUBCELL_MODEL_TYPES, SUBCELL_CHANNEL_CONFIGS
from prot_loc_benchmark.preprocessing.subcell import SubCellPreprocessor
from prot_loc_benchmark.representations.subcell_extract import InferenceWrapper, select_channels
from prot_loc_benchmark.representations.subcell_manifest import load_preflight, save_json
from prot_loc_benchmark.representations.subcell_allele_data import MisLocusSubCellDataset
from prot_loc_benchmark.representations.subcell_protocol import model_config
from prot_loc_benchmark.provenance import code_fingerprint, sha256
from prot_loc_benchmark.representations.subcell_run import runtime_info
from prot_loc_benchmark.representations.subcell_training import load_pretrained_weights

def portable_min_max_standardize():
    """SubCellPortable's own ``inference.min_max_standardize``, taken verbatim from the vendored
    file (importing ``inference`` needs scikit-image, which the locked SubCell env lacks)."""
    import ast
    path = REPO_ROOT / 'vendor/subcellportable/inference.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'min_max_standardize')
    namespace = {'torch': torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
    return namespace['min_max_standardize']


# SubCellPortable slot letters -> MisLocus crop file (see config.SUBCELL_CHANNEL_CONFIGS).
PORTABLE_SLOTS = {'r': 'agp.npy', 'y': 'mito.npy', 'b': 'dna.npy', 'g': 'gfp.npy'}


def portable_reference(rows, channels, family, weights, device):
    """Independent SubCellPortable embedding of real crops (see module docstring)."""
    config_path = REPO_ROOT / 'vendor/subcellportable/models' / channels / SUBCELL_MODEL_TYPES[family] / 'model_config.yaml'
    portable_config = yaml.safe_load(config_path.read_text())['model_config']
    assert portable_config['vit_model']['num_channels'] == len(channels)
    model = ViTPoolClassifier(portable_config)
    model.load_model_dict(str(weights), [])
    model = model.eval().to(device)
    crops = []
    for row in rows:
        crops.append(np.stack([np.load(Path(row.base_path) / PORTABLE_SLOTS[slot], mmap_mode='r',
                                       allow_pickle=False)[int(row.cell_idx)] for slot in channels]))
    image = torch.from_numpy(np.stack(crops).astype(np.float32)).to(device)
    preprocess = SubCellPreprocessor()  # geometry constants only; normalization below is SubCellPortable's
    image = F.interpolate(image, size=preprocess.rescaled_size, mode='bilinear', align_corners=False)
    o = preprocess.crop_offset
    image = portable_min_max_standardize()(image[:, :, o:o + preprocess.output_size, o:o + preprocess.output_size])
    with torch.inference_mode():
        return np.concatenate([model.pool_model(model.encoder(chunk, output_attentions=False).last_hidden_state)[0]
                               .cpu().numpy() for chunk in image.split(2)]), config_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights-root', type=Path, required=True)
    parser.add_argument('--channels', choices=sorted(SUBCELL_CHANNEL_CONFIGS), default='rybg')
    parser.add_argument('--mae-sha256', help='Default: configs/subcell_finetune_mae.yaml (rybg only)')
    parser.add_argument('--vit-sha256', help='Default: configs/subcell_finetune_vit.yaml (rybg only)')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--preflight', type=Path, help='Optional real T1/T2/T3 channel/row/parity check; never T4')
    parser.add_argument('--save-embeddings', type=Path, help='Optional .npz of extractor outputs (regression checks)')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high')
    expected_sha = {}
    for family in ('mae', 'vit'):
        given = getattr(args, f'{family}_sha256')
        if given is None:
            if args.channels != 'rybg':
                parser.error('Pass --mae-sha256/--vit-sha256 for non-rybg weights')
            given = yaml.safe_load((REPO_ROOT / f'configs/subcell_finetune_{family}.yaml').read_text())['pretrained_sha256']
        expected_sha[family] = given
    input_evidence = {'kind': 'synthetic uint16', 'seed': 2026}
    selected_rows = None
    if args.preflight:
        frame, classes, _, evidence = load_preflight(args.preflight)
        eligible = frame.loc[frame.split.isin(['train', 'val'])].copy()
        eligible['replicate'] = eligible.Metadata_Plate.str[-2:]
        selected = eligible.groupby(['batch_id', 'replicate'], sort=True).head(2)
        assert set(selected.replicate) == {'T1', 'T2', 'T3'}
        dataset = MisLocusSubCellDataset(selected, classes)
        images = []
        for index, row in selected.iterrows():
            image = dataset[index]['image']
            for channel, name in enumerate(('agp.npy', 'mito.npy', 'dna.npy', 'gfp.npy')):
                raw = np.load(Path(row.base_path) / name, mmap_mode='r', allow_pickle=False)
                np.testing.assert_array_equal(image[channel].numpy(), raw[int(row.cell_idx)].astype(np.float32))
            images.append(image)
        image = torch.stack(images).to(args.device)
        selected_rows = list(selected.itertuples())
        input_evidence = {'kind': 'real canonical T1/T2/T3 only', 'cell_ids': selected.cell_id.tolist(),
                          'manifest_sha256': evidence['manifest_sha256'], 'release': evidence['release']['revision']}
    else:
        image = torch.randint(0, 65536, (2, 4, 128, 128), generator=torch.Generator().manual_seed(2026)).float().to(args.device)
    num_channels = len(SUBCELL_CHANNEL_CONFIGS[args.channels])
    prepared = SubCellPreprocessor()(select_channels(image, args.channels))
    assert prepared.shape[1] == num_channels
    reports, saved = [], {}
    for family in ('mae', 'vit'):
        weights = args.weights_root / SUBCELL_MODEL_TYPES[family] / 'encoder.pth'
        wrapper = InferenceWrapper(family, None, torch.device(args.device), num_channels)
        load_pretrained_weights(SimpleNamespace(encoder=wrapper.encoder, pool_model=wrapper.pool_model),
                                weights, expected_sha[family])
        backbone = model_config(family, num_channels)['mae_model' if family == 'mae' else 'vit_model']['args']
        portable = ViTInferenceModel(ViTConfig(**backbone), add_pooling_layer=False).eval().to(args.device)
        portable.load_state_dict(wrapper.encoder.state_dict(), strict=True)
        pool = GatedAttentionPooler(768, 512, 2).eval().to(args.device)
        pool.load_state_dict({k.replace('attention_v.1.', 'attention_v.0.').replace('attention_u.1.', 'attention_u.0.'): v
                             for k, v in wrapper.pool_model.state_dict().items()}, strict=True)
        with torch.inference_mode():
            actual = np.concatenate([wrapper.extract(chunk) for chunk in prepared.split(2)])
            repeated = np.concatenate([wrapper.extract(chunk) for chunk in prepared.split(2)])
            expected = np.concatenate([pool(portable(chunk, output_attentions=False).last_hidden_state)[0].cpu().numpy()
                                       for chunk in prepared.split(2)])
        np.testing.assert_array_equal(actual, repeated)
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
        report = {'family': family, 'channels': args.channels, 'num_channels': num_channels,
                  'shape': list(actual.shape), 'dtype': str(actual.dtype),
                  'max_absolute_portable_difference': float(np.max(np.abs(actual - expected))),
                  'repeat_difference': float(np.max(np.abs(actual - repeated))),
                  'pretrained_sha256': expected_sha[family]}
        del portable, pool
        if selected_rows is not None:
            independent, config_path = portable_reference(selected_rows, args.channels, family, weights, args.device)
            np.testing.assert_allclose(actual, independent, atol=1e-4, rtol=1e-4)
            report.update(max_absolute_independent_portable_difference=float(np.max(np.abs(actual - independent))),
                          independent_portable_config=str(config_path.relative_to(REPO_ROOT)),
                          independent_portable_config_sha256=sha256(config_path))
        saved[family] = actual
        reports.append(report)
        del wrapper
    if args.save_embeddings:
        np.savez(args.save_embeddings, **saved)
    save_json(args.output, {'checks': reports, 'runtime': runtime_info(), 'code_sha256': code_fingerprint(),
                            'input': input_evidence, 'atol': 1e-4, 'rtol': 1e-4, 'channels': args.channels})
    print('PASS: both full-size frozen encoders/pools match portable outputs and repeat exactly', reports)


if __name__ == '__main__':
    main()
