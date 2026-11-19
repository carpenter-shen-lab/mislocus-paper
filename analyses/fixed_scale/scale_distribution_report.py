#!/usr/bin/env python3
"""How far does the fixed per-plate scale move SubCell's input distribution? (rebuttal #36)

Deterministic sample per plate: the scale table's reference cells (the ``--wt`` disease_wt
cells with the smallest sha256(cell_id)) plus the ``--alleles`` variant cells with the
smallest sha256(cell_id). On native 128 x 128 crops of the AGP, DNA, GFP (rbg) channels it
compares the two input normalizations:

* ``cell_minmax``: SubCellPortable's joint per-cell min-max over the three channels;
* ``plate_fixed``: clip((x - lo) / (hi - lo), 0, 1) with the plate's fixed lo / hi.

Reported per channel and batch: mean pixel value, fraction of pixels clipped at 0 / 1,
the between-cell coefficient of variation of the per-cell mean, the Spearman correlation of
the transformed per-cell mean with the raw per-cell mean (how well between-cell intensity
differences survive), and the 1-Wasserstein distance between the pooled pixel
distributions of the two normalizations. Bilinear upsampling is a convex combination of
pixels, so native-crop statistics approximate the 448 x 448 model input; exact clipping
fractions on the model input for every cell are recorded by the extractor.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wasserstein_distance

RBG = ('agp', 'dna', 'gfp')
COLUMNS = ['cell_id', 'batch_id', 'Metadata_Plate', 'Metadata_node_type', 'base_path', 'cell_idx']


def pick(frame, kind, n):
    sub = frame.loc[frame.Metadata_node_type == kind].copy()
    sub['hash'] = sub.cell_id.map(lambda c: hashlib.sha256(c.encode()).hexdigest())
    return sub.sort_values(['Metadata_Plate', 'hash']).groupby('Metadata_Plate').head(n)


def plate_stats(job):
    plate, cells, scale = job
    lo = np.array([scale[c]['lo'] for c in RBG], dtype=np.float32)[:, None, None]
    hi = np.array([scale[c]['hi'] for c in RBG], dtype=np.float32)[:, None, None]
    rows = []
    pixels = {'cell_minmax': [[] for _ in RBG], 'plate_fixed': [[] for _ in RBG]}
    rng = np.random.default_rng(int(hashlib.sha256(plate.encode()).hexdigest()[:8], 16))
    for base, group in cells.groupby('base_path', sort=True):
        arrays = [np.load(Path(base) / f'{c}.npy', mmap_mode='r') for c in RBG]
        for kind, idx in zip(group.Metadata_node_type, group.cell_idx):
            x = np.stack([np.asarray(a[idx], dtype=np.float32) for a in arrays])
            mm = (x - x.min()) / (x.max() - x.min() + 1e-6)
            f = (x - lo) / (hi - lo)
            row = {'kind': kind, 'plate': plate}
            for c, name in enumerate(RBG):
                row[f'raw_{name}'] = float(x[c].mean())
                row[f'mm_{name}'] = float(mm[c].mean())
                row[f'fx_{name}'] = float(np.clip(f[c], 0, 1).mean())
                row[f'low_{name}'] = float((f[c] < 0).mean())
                row[f'high_{name}'] = float((f[c] > 1).mean())
                sel = rng.integers(0, x[c].size, 64)
                pixels['cell_minmax'][c].append(mm[c].ravel()[sel])
                pixels['plate_fixed'][c].append(np.clip(f[c], 0, 1).ravel()[sel])
            rows.append(row)
    return plate, pd.DataFrame(rows), {k: [np.concatenate(v) for v in vs] for k, vs in pixels.items()}


def summarize(df, px):
    out = {'cells': int(len(df))}
    # Between-cell statistics are computed WITHIN each plate (raw units are not comparable across
    # plates) and summarized by the median over plates.
    plates = df.groupby('plate')
    for c, name in enumerate(RBG):
        raw = df[f'raw_{name}']
        entry = {'raw_mean_intensity_cv_between_cells_within_plate_median': float(
            plates[f'raw_{name}'].agg(lambda s: s.std() / s.mean()).median())}
        for key, label in (('mm', 'cell_minmax'), ('fx', 'plate_fixed')):
            v = df[f'{key}_{name}']
            entry[label] = {'mean_pixel_value': float(v.mean()),
                            'median_cell_mean': float(v.median()),
                            'cv_between_cells_of_cell_mean_within_plate_median': float(
                                plates[f'{key}_{name}'].agg(lambda s: s.std() / s.mean()).median()),
                            'spearman_cell_mean_vs_raw_within_plate_median': float(plates.apply(
                                lambda g: spearmanr(g[f'{key}_{name}'], g[f'raw_{name}']).statistic).median())}
        entry['plate_fixed']['fraction_clipped_low'] = float(df[f'low_{name}'].mean())
        entry['plate_fixed']['fraction_clipped_high'] = float(df[f'high_{name}'].mean())
        entry['wasserstein_pixels_cell_minmax_vs_plate_fixed'] = float(
            wasserstein_distance(px['cell_minmax'][c], px['plate_fixed'][c]))
        out[name] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preflight', type=Path, required=True)
    ap.add_argument('--scale-table', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--wt', type=int, default=1024)
    ap.add_argument('--alleles', type=int, default=512)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    table = json.loads(a.scale_table.read_text())
    frame = pd.read_parquet(a.preflight / 'manifest.parquet', columns=COLUMNS)
    sample = pd.concat([pick(frame, 'disease_wt', a.wt), pick(frame, 'allele', a.alleles)])
    jobs = [(p, g, table['plates'][p]['channels']) for p, g in sample.groupby('Metadata_Plate', sort=True)]
    with ProcessPoolExecutor(a.workers) as pool:
        results = list(pool.map(plate_stats, jobs))
    batch_of = {p: table['plates'][p]['batch'] for p, _, _ in jobs}
    frames, report = [], {'scale_table_sha256': hashlib.sha256(a.scale_table.read_bytes()).hexdigest(),
                          'sample': f'per plate {a.wt} disease_wt + {a.alleles} allele cells (smallest sha256(cell_id))',
                          'space': 'native 128x128 crops, rbg channels', 'batches': {}}
    pooled_px = {k: [[] for _ in RBG] for k in ('cell_minmax', 'plate_fixed')}
    by_batch = {}
    for plate, df, px in results:
        df['batch'] = batch_of[plate]
        frames.append(df)
        by_batch.setdefault(batch_of[plate], []).append(px)
        for k in pooled_px:
            for c in range(len(RBG)):
                pooled_px[k][c].append(px[k][c])
    allcells = pd.concat(frames, ignore_index=True)
    for batch, pxs in sorted(by_batch.items()):
        px = {k: [np.concatenate([p[k][c] for p in pxs]) for c in range(len(RBG))] for k in pooled_px}
        report['batches'][batch] = summarize(allcells[allcells.batch == batch], px)
    report['all'] = summarize(allcells, {k: [np.concatenate(v) for v in vs] for k, vs in pooled_px.items()})
    for kind in ('disease_wt', 'allele'):
        sub = allcells[allcells.kind == kind]
        report[f'all_{kind}'] = {n: {'fraction_clipped_low': float(sub[f'low_{n}'].mean()),
                                     'fraction_clipped_high': float(sub[f'high_{n}'].mean())} for n in RBG}
    a.output.write_text(json.dumps(report, indent=1) + '\n')
    allcells.to_parquet(a.output.with_suffix('.cells.parquet'), index=False)
    print(json.dumps(report['all'], indent=1))


if __name__ == '__main__':
    main()
