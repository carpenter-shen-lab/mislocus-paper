#!/usr/bin/env python3
"""Issue #28: CellProfiler control-classifier TreeSHAP on the protocol-v2 control population (CPU).

Same design as the paper figure (release candidate ``shap-GFP`` / ``shap-ALL``; mislocus-cleanup
``qualify_treeshap_panel.py`` and ``report_treeshap_panel.py``):

* Batch 13, T4 test plate, CellProfiler GFP and ALL feature panels;
* control classifiers refitted on CPU with the native parameters (XGBOOST_PARAMS, n_jobs=1,
  random_state=0, scale_pos_weight = n_variant/n_WT) on the identical train/test cells;
* qualified when the CPU held-out AUROC is at least 0.90;
* per classifier the mean |logit TreeSHAP| (``pred_contribs``) over its T4 test cells;
* feature estimate = mean over qualified classifiers; 95% percentile CI from 10,000 classifier
  bootstrap resamples (seed 42); ranking by the estimate (fixed, not re-ranked per draw).

What changes under v2: the classifiers are the v2 calibration population of
``runs/issue-18/scoring/v2-attempt-001`` (folds on at least two of T1-T3, imbalance cap 5,
controls filtered like variants), read from its ``controls.parquet``; every refit must reproduce
that row's cell counts.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC, WS  # noqa: E402,F401

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

RELEASED = WS + 'data'
V2 = (WORK + 'runs/issue-18/scoring/v2-attempt-001/scores/xgb/cellprofiler')
BATCH = '2025_01_27_Batch_13'
AUROC_MIN = 0.90
N_BOOT, SEED = 10000, 42
_STATE = {}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bootstrap(matrix: np.ndarray, n_boot=N_BOOT, seed=SEED):
    """Classifier bootstrap of the feature-wise mean (rows = classifiers), as report_treeshap_panel.py."""
    count = matrix.shape[0]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, count, size=(n_boot, count), dtype=np.int64)
    weights = np.zeros((n_boot, count), dtype=np.int16)
    np.add.at(weights, (np.arange(n_boot)[:, None], draws), 1)
    boot = (weights.astype(np.float64) @ matrix) / count
    lo, hi = np.quantile(boot, [.025, .975], axis=0, method='linear')
    return matrix.mean(axis=0), lo, hi


def fit_one(job):
    import xgboost
    from sklearn.metrics import roc_auc_score
    from prot_loc_benchmark.config import XGBOOST_PARAMS
    X_train, y_train, X_test, y_test = _STATE['tasks'][job]
    n_pos, n_neg = int((y_train == 1).sum()), int((y_train == 0).sum())
    params = {**XGBOOST_PARAMS, 'n_jobs': 1, 'random_state': 0, 'scale_pos_weight': n_neg / n_pos, 'device': 'cpu'}
    clf = xgboost.XGBClassifier(**params)
    clf.fit(X_train, y_train)
    auroc = float(roc_auc_score(y_test, clf.predict_proba(X_test)[:, 1]))
    vector = None
    if auroc >= AUROC_MIN:
        contribs = clf.get_booster().predict(xgboost.DMatrix(X_test, nthread=1), pred_contribs=True)
        vector = np.abs(contribs[:, :-1]).mean(axis=0, dtype=np.float64)  # last column is the bias term
    return job, auroc, vector


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    a.output.mkdir(parents=True, exist_ok=False)
    from prot_loc_benchmark.classification.cv import generate_folds, split_fold
    from prot_loc_benchmark.classification.pairs import build_control_pairs, get_pair_data
    from prot_loc_benchmark.workflows.features import load_artifact
    features_path = RELEASED / 'representations/cellprofiler' / BATCH / 'features.parquet'
    spec_path = ROOT / 'configs/analysis/specs/cellprofiler' / f'{BATCH}.json'
    frame, spec, validation = load_artifact(features_path, spec_path, batch=BATCH)
    controls = {ch: pl.read_parquet(V2 / ch / BATCH / 'controls.parquet') for ch in ['GFP', 'ALL']}
    wanted = {ch: {r['classifier_id']: r for r in c.iter_rows(named=True)} for ch, c in controls.items()}
    tasks, meta = {}, {}
    for pair in build_control_pairs(frame.lazy()):
        if not any(cid.startswith(pair.pair_id + '__') for ch in wanted for cid in wanted[ch]):
            continue
        pair_frame = get_pair_data(frame, pair)
        for fold in generate_folds(pair_frame, 'single_rep', test_split='t4', train_plate_rule='at_least_two_of_three'):
            train, test = split_fold(pair_frame, fold, 'single_rep')
            for ch in ['GFP', 'ALL']:
                cid = f'{pair.pair_id}__{ch}__fold{fold.fold_id}'
                if cid not in wanted[ch]:
                    continue
                row = wanted[ch][cid]
                assert (int((train['Label'] == 1).sum()), int((train['Label'] == 0).sum()), test.height) == (
                    row['n_train_ref'], row['n_train_var'], row['n_test']), cid
                features = spec['channels'][ch]
                tasks[cid] = (train.select(features).to_numpy().astype(np.float32), train['Label'].to_numpy(),
                              test.select(features).to_numpy().astype(np.float32), test['Label'].to_numpy())
                meta[cid] = {'channel': ch, 'gpu_auroc_v2': row['auroc'], 'n_train_ref': row['n_train_ref'],
                             'n_train_var': row['n_train_var'], 'n_test': row['n_test'], 'category': row['category']}
    for ch in wanted:
        missing = set(wanted[ch]) - set(tasks)
        assert not missing, (ch, sorted(missing)[:5])
    _STATE['tasks'] = tasks
    with ThreadPoolExecutor(a.workers) as pool:  # XGBoost releases the GIL; no fork after polars threads start
        results = list(pool.map(fit_one, sorted(tasks)))
    rows, vectors = [], {'GFP': [], 'ALL': []}
    for cid, auroc, vector in results:
        qualified = vector is not None
        rows.append({'classifier_id': cid, **meta[cid], 'cpu_auroc': auroc, 'qualified': qualified})
        if qualified:
            vectors[meta[cid]['channel']].append((cid, vector))
    pl.DataFrame(rows).sort('channel', 'classifier_id').write_csv(a.output / 'classifiers.csv')
    summary = {}
    for ch, items in vectors.items():
        features = spec['channels'][ch]
        matrix = np.vstack([v for _, v in items])
        estimate, lo, hi = bootstrap(matrix)
        order = np.argsort(-estimate, kind='stable')
        ranking = pl.DataFrame([{'rank': r, 'feature_index': int(i), 'feature': features[i], 'mean_absolute_logit_SHAP': float(estimate[i]),
                                 'CI_lower': float(lo[i]), 'CI_upper': float(hi[i])} for r, i in enumerate(order, 1)])
        ranking.write_csv(a.output / f'{ch}-all-feature-rankings.csv')
        ranking.head(10).write_csv(a.output / f'{ch}.csv')
        np.save(a.output / f'{ch}-per-classifier-shap.npy', matrix, allow_pickle=False)
        summary[ch] = {'control_classifiers_v2': len(wanted[ch]), 'qualified_cpu_auroc_ge_0.90': len(items),
                       'features': len(features), 'top3': ranking['feature'].head(3).to_list()}
    receipt = {'design': __doc__, 'batch': BATCH, 'auroc_min': AUROC_MIN, 'n_boot': N_BOOT, 'seed': SEED, 'summary': summary,
               'inputs_sha256': {str(features_path): validation['features_sha256'], str(spec_path): validation['specification_sha256'],
                                 **{str(V2 / ch / BATCH / 'controls.parquet'): sha(V2 / ch / BATCH / 'controls.parquet') for ch in wanted}},
               'script_sha256': sha(__file__)}
    (a.output / 'receipt.json').write_text(json.dumps(receipt, indent=1) + '\n')
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
