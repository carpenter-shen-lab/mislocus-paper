#!/usr/bin/env python3
"""Consistency of new frozen SubCell features with the released April-extractor features (issue #4 plan 3).

Feature-level (per batch, read-only): cells are matched on (Plate, Well, Site, ObjectNumber); reported are
cell overlap, the shared SubCell feature columns, and on shared cells and columns:
* per-feature Pearson r across cells (median / 5th percentile / min);
* per-cell Pearson r across features (median / 5th percentile), on a fixed random sample of cells;
* per-well profile Pearson r across features (well means; median / 5th percentile);
* allele-level: per-feature Pearson r of per-allele mean profiles (median).
Both inputs are post-06 features.parquet files (each its own normalization and feature selection), so
r < 1 reflects both the extractor and the preprocessing lineage.

Score-level (optional): --scores NEW_RUN MODEL REF_RUN REF_MODEL TASK compares per-allele scores of two
completed evaluator outputs (Spearman, Pearson, hit agreement under the evaluator's own threshold).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

KEY = ['Metadata_Plate', 'Metadata_Well', 'Metadata_Site', 'Metadata_ObjectNumber']
BATCHES = ["2024_01_23_Batch_7", "2024_02_06_Batch_8", "2025_01_27_Batch_13",
           "2025_01_28_Batch_14", "2025_03_17_Batch_15", "2025_03_17_Batch_16"]


def colwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def rowwise_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return colwise_pearson(a.T, b.T)


def q(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    return {'median': float(np.median(x)), 'p05': float(np.quantile(x, .05)), 'min': float(x.min()), 'n': int(x.size)}


def features(path: Path) -> list[str]:
    return [c for c in pq.ParquetFile(path).schema_arrow.names if c.startswith('SubCell_')]


def compare_batch(new: Path, ref: Path, sample: int, seed: int) -> dict:
    shared = sorted(set(features(new)) & set(features(ref)), key=lambda c: int(c.split('_')[1]))
    meta = KEY + ['Metadata_gene_allele']
    a = pl.read_parquet(new, columns=meta + shared)
    b = pl.read_parquet(ref, columns=meta + shared)
    j = a.join(b, on=KEY, how='inner', suffix='__ref')
    if (j['Metadata_gene_allele'] != j['Metadata_gene_allele__ref']).any():
        raise ValueError('allele label disagreement on matched cells')
    x = j.select(shared).to_numpy().astype(np.float64)
    y = j.select([c + '__ref' for c in shared]).to_numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    rows = rng.choice(len(x), size=min(sample, len(x)), replace=False)
    wells = j.select(['Metadata_Plate', 'Metadata_Well']).with_row_index('i').group_by(
        ['Metadata_Plate', 'Metadata_Well'], maintain_order=True).agg('i')
    alleles = j.select('Metadata_gene_allele').with_row_index('i').group_by('Metadata_gene_allele', maintain_order=True).agg('i')
    wx = np.stack([x[np.asarray(i)].mean(0) for i in wells['i']])
    wy = np.stack([y[np.asarray(i)].mean(0) for i in wells['i']])
    ax = np.stack([x[np.asarray(i)].mean(0) for i in alleles['i']])
    ay = np.stack([y[np.asarray(i)].mean(0) for i in alleles['i']])
    return {'cells_new': a.height, 'cells_reference': b.height, 'cells_shared': j.height,
            'cells_only_new': a.height - j.height, 'cells_only_reference': b.height - j.height,
            'features_new': len(features(new)), 'features_reference': len(features(ref)), 'features_shared': len(shared),
            'per_feature_r': q(colwise_pearson(x, y)), 'per_cell_r_sample': q(rowwise_pearson(x[rows], y[rows])),
            'per_well_profile_r': q(rowwise_pearson(wx, wy)), 'wells': len(wx),
            'per_feature_r_of_allele_means': q(colwise_pearson(ax, ay)), 'alleles': len(ax)}


def compare_scores(new_run: Path, model: str, ref_run: Path, ref_model: str, task: str) -> dict:
    from scipy.stats import pearsonr, spearmanr
    out = {}
    value = 'auroc_mean' if task == 'xgb' else 'mAP_vs_ref_norm'
    hit = 'is_hit'
    frames = []
    for batch in BATCHES:
        n = pl.read_parquet(new_run / 'scores' / task / model / 'EMBED' / batch / 'scores.parquet')
        r = pl.read_parquet(ref_run / 'scores' / task / ref_model / 'EMBED' / batch / 'scores.parquet')
        keys = [c for c in ('Metadata_gene_allele', 'allele_var') if c in n.columns][:1]
        if not keys:
            raise ValueError(f'no allele column in {n.columns}')
        cols = [c for c in (value, hit) if c in n.columns and c in r.columns]
        j = n.select(keys + cols).join(r.select(keys + cols), on=keys, suffix='__ref').with_columns(pl.lit(batch).alias('batch'))
        frames.append(j)
    j = pl.concat(frames).drop_nulls(value)
    v, w = j[value].to_numpy(), j[value + '__ref'].to_numpy()
    out = {'task': task, 'pairs': j.height, 'spearman': float(spearmanr(v, w).statistic), 'pearson': float(pearsonr(v, w).statistic)}
    if hit in j.columns:
        h, g = j[hit].to_numpy().astype(bool), j[hit + '__ref'].to_numpy().astype(bool)
        out.update(hits_new=int(h.sum()), hits_reference=int(g.sum()), hits_both=int((h & g).sum()),
                   hit_agreement=float((h == g).mean()))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--new-root', type=Path, help='.../representations/<new model>')
    ap.add_argument('--reference-root', type=Path, help='.../representations/<released model>')
    ap.add_argument('--scores', nargs=5, action='append', default=[], metavar=('NEW_RUN', 'MODEL', 'REF_RUN', 'REF_MODEL', 'TASK'))
    ap.add_argument('--sample', type=int, default=50000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    report = {'new_root': str(a.new_root), 'reference_root': str(a.reference_root), 'key': KEY, 'batches': {}, 'scores': []}
    if a.new_root:
        for batch in BATCHES:
            report['batches'][batch] = compare_batch(a.new_root / batch / 'features.parquet',
                                                     a.reference_root / batch / 'features.parquet', a.sample, a.seed)
            print(batch, json.dumps({k: v for k, v in report['batches'][batch].items() if not isinstance(v, dict)}), flush=True)
    for new_run, model, ref_run, ref_model, task in a.scores:
        report['scores'].append({'new': [new_run, model], 'reference': [ref_run, ref_model],
                                 **compare_scores(Path(new_run), model, Path(ref_run), ref_model, task)})
        print(json.dumps(report['scores'][-1]), flush=True)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
