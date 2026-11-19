#!/usr/bin/env python3
"""Level 2: rescore a paper setting from its released features with the mislocus package (the paper's evaluation core).

    python pipeline/score.py --setting cellprofiler-gfp --task xgb --backend gpu [--batch 2025_03_17_Batch_15] [--compare]
Writes $MISLOCUS_WORK/scores/<task>/<setting>/<batch>/{scores,controls[,classifier-metrics]}.parquet. --compare checks the result
against the released scores ($MISLOCUS_DATA/results/scores). XGBoost: the paper fitted on GPU (CUDA xgboost 3.2.0, one GPU UUID
in CUDA_VISIBLE_DEVICES); CPU gives near-identical AUROCs. Retrieval (pa) runs on CPU and is exact.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import polars as pl


def main() -> int:
    import mislocus as ml
    from mislocus import detect, retrieve
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--setting', required=True)
    ap.add_argument('--task', choices=['xgb', 'pa'], required=True)
    ap.add_argument('--batch', nargs='+', default=ml.BATCHES)
    ap.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    ap.add_argument('--compare', action='store_true')
    a = ap.parse_args()
    ds = ml.load()
    out_root = Path(os.environ.get('MISLOCUS_WORK', 'work')) / 'scores' / a.task / a.setting
    rep, ch = ds.registry[a.setting]['unified_name'].split('/')
    bad = 0
    for b in a.batch:
        frame = ds.features(a.setting, b)
        cols = ds.columns(a.setting, b)
        res = detect.score_xgb(frame, {ch: cols}, backend=a.backend, model=rep) if a.task == 'xgb' else \
            retrieve.score_pa(frame, {ch: cols}, model=rep, workers=4)
        o = out_root / b
        o.mkdir(parents=True, exist_ok=True)
        for k, v in res.items():
            v.write_parquet(o / f"{k.replace('_', '-')}.parquet")
        if a.compare:
            ref = pl.read_parquet(ds.root / ds.registry[a.setting]['scores'][a.task] / b / 'scores.parquet')
            key, col, hit = (['pair_id', 'channel'], 'auroc_mean', 'is_hit') if a.task == 'xgb' else \
                (['Metadata_gene_allele', 'channel'], 'mAP_vs_ref_norm', 'reporting_hit')
            x, y = ref.sort(key), res['scores'].sort(key)
            same = x.select(key).equals(y.select(key))
            d = float(np.abs(x[col].to_numpy() - y[col].to_numpy()).max()) if same else float('nan')
            h = int((x[hit] != y[hit]).sum()) if same else -1
            print(f'{a.setting} {a.task} {b}: variants {y.height}, same ids {same}, max |{col} diff| {d}, hit-call differences {h}')
            bad += (not same) or h != 0 or (a.backend == 'gpu' or a.task == 'pa') and d != 0
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
