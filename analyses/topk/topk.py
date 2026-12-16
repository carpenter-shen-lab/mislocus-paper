"""Issue #7 part 3: non-circular top-K feature subsets (reduced, approved version).

Stages
  importance <setting> <batch> <workers>
        Inner XGB classifiers trained AND validated within T1-T3 only (leave-one-plate-out among
        T1/T2/T3; T4 rows are dropped before pair construction, so T4 never enters selection).
        Protocol v2 eligibility for the ranking: >=2 training plates, all T1-T3, each replicate once;
        native fold minimums (>=50 train, >=10 test cells, both classes, ratio <=100); training
        imbalance <= 5; finite inner AUROC. Full gain vectors (XGB feature_importances_ =
        normalized gain) are persisted for every classifier.
  rank  Global ranking per setting = sum of normalized gain over eligible inner classifiers across
        all batches (the aggregation of the original 10h script, which summed over all folds 0-3,
        i.e. including the folds tested on T4 and trained with T4).
  cache <setting> <batch>
        Writes the admitted batch frame as uncompressed Arrow IPC (memory-mapped by workers).
  pa <setting> <batch> <workers>
        Native score_pa (unchanged src) on T4 queries for K in {10,25,50,100,200} (only K < number
        of channel features) with the top-K subset and 20 random-K subsets. The full set is run 002.
  hpa <workers>
        Native score_hpa on run-002 pooled T4 reference cells for the same subsets.

Settings: cellprofiler:ALL, cellprofiler:GFP, subcell_finetuned_vit:EMBED.
CPU only; XGB tree_method hist, n_jobs=1 per classifier, parallel across spawned processes.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host (paper/paths.py); set MISLOCUS_DATA and
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / 'paper'))  # MISLOCUS_WORK (outputs and unreleased inputs)
from paths import RUN002, WS  # noqa: E402,F401

import json, os, sys, time, hashlib, shutil, traceback
from pathlib import Path

import numpy as np
import polars as pl

WT = Path(__file__).resolve().parents[2]   # repository root (configs/analysis/specs, annotations); the #7 run used the identical files of its worktree
DATA = (WS + 'data/representations')
R002 = (RUN002 + '')
WORK_OUT = Path(os.environ.get('MISLOCUS_WORK', WT / 'work')) / 'topk'
OUT = WORK_OUT / 'out'
CACHE = WORK_OUT / 'cache'
BATCHES = ['2024_01_23_Batch_7', '2024_02_06_Batch_8', '2025_01_27_Batch_13',
           '2025_01_28_Batch_14', '2025_03_17_Batch_15', '2025_03_17_Batch_16']
KS = [10, 25, 50, 100, 200]
N_RANDOM = 20
MAX_IMBALANCE = 5.0
SETTINGS = {'cellprofiler:ALL': ('cellprofiler', 'ALL'), 'cellprofiler:GFP': ('cellprofiler', 'GFP'),
            'subcell_finetuned_vit:EMBED': ('subcell_finetuned_vit', 'EMBED')}
SETTING_KEY = {'cellprofiler:ALL': 1, 'cellprofiler:GFP': 2, 'subcell_finetuned_vit:EMBED': 3}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def load(model, batch):
    from prot_loc_benchmark.workflows.features import load_artifact
    return load_artifact(DATA / model / batch / 'features.parquet', WT / 'configs/analysis/specs' / model / f'{batch}.json', batch=batch)


def _ctx():
    # Polars' thread pool is not fork-safe (a fork-based first attempt deadlocked); use spawned workers.
    from multiprocessing import get_context
    os.environ['POLARS_MAX_THREADS'] = '1'
    return get_context('spawn')


# ---------------------------------------------------------------- importance
def _train_pair(task):
    pair, folds, pair_frame, channels = task
    out = []
    for fold in folds:
        out.extend(_train_one(pair, fold, pair_frame, channels))
    return out


def _train_one(pair, fold, pair_frame, channels):
    from prot_loc_benchmark.classification.cv import split_fold
    from prot_loc_benchmark.classification.train import train_and_predict
    from prot_loc_benchmark.classification.metrics import compute_classifier_metrics
    from prot_loc_benchmark.config import XGBOOST_PARAMS
    train, test = split_fold(pair_frame, fold, 'single_rep')
    out = []
    for ch, cols in channels.items():
        res = train_and_predict(train, test, cols, device='cpu', xgb_params={**XGBOOST_PARAMS, 'n_jobs': 1, 'random_state': 0})
        if res is None:
            continue
        preds, labels, imp = res
        m = compute_classifier_metrics(preds, labels)
        npos, nneg = int((train['Label'] == 1).sum()), int((train['Label'] == 0).sum())
        out.append(dict(pair_id=pair.pair_id, category=pair.category, allele_var=pair.allele_var, channel=ch,
                        fold_id=fold.fold_id, train_plates=','.join(sorted(fold.train_plates)),
                        test_plate=fold.test_plates[0], n_train_ref=npos, n_train_var=nneg, n_test=test.height,
                        imbalance=max(npos, nneg) / max(min(npos, nneg), 1), auroc=float(m.get('auroc', np.nan)),
                        gains=np.array([imp[c] for c in cols], dtype=np.float64)))
    return out


def stage_importance(setting, batch, workers):
    from prot_loc_benchmark.classification.cv import generate_folds, split_fold
    from prot_loc_benchmark.classification.pairs import build_experimental_pairs, build_cpc_pairs, get_pair_data
    model, channel = SETTINGS[setting]
    dest = OUT / 'importance' / setting.replace(':', '-') / batch
    if (dest / 'done.json').exists():
        print('skip', dest); return
    frame, spec, report = load(model, batch)
    n_all = frame.height
    t13 = frame.filter(~pl.col('Metadata_Plate').str.ends_with('T4'))
    del frame
    assert t13['Metadata_Plate'].str.contains(r'T[123]$').all(), 'non T1-T3 plate in inner data'
    channels = {channel: spec['channels'][channel]}
    pairs = build_experimental_pairs(t13.lazy()) + build_cpc_pairs(t13.lazy())
    tasks, skipped = [], []
    n_folds = 0
    for pair in pairs:
        pf = get_pair_data(t13, pair)
        kept = []
        for fold in generate_folds(pf, 'single_rep'):
            reps = [p[-2:] for p in fold.train_plates]
            if not (len(fold.train_plates) >= 2 and all(r in ('T1', 'T2', 'T3') for r in reps) and len(set(reps)) == len(reps)):
                skipped.append(dict(pair_id=pair.pair_id, fold_id=fold.fold_id, reason='fewer than two T1-T3 training plates')); continue
            tr, te = split_fold(pf, fold, 'single_rep')
            c = tr['Label'].value_counts()['count']
            if tr.height < 50 or te.height < 10 or len(c) != 2 or te['Label'].n_unique() != 2 or c.max() / c.min() > 100:
                skipped.append(dict(pair_id=pair.pair_id, fold_id=fold.fold_id, reason='native fold minimums')); continue
            kept.append(fold)
        if kept:
            n_folds += len(kept)
            tasks.append((pair, kept, pf.select('Metadata_Plate', 'Label', *channels[channel]), channels))
    print(setting, batch, 'pairs', len(pairs), 'tasks', len(tasks), 'folds', n_folds, flush=True)
    t0 = time.time()
    rows = []
    with _ctx().Pool(workers) as pool:
        for i, out in enumerate(pool.imap_unordered(_train_pair, tasks)):
            rows.extend(out)
            if i % 100 == 0:
                print(f'{i}/{len(tasks)} {time.time() - t0:.0f}s', flush=True)
    dest.mkdir(parents=True, exist_ok=True)
    cols = channels[channel]
    rows.sort(key=lambda r: (r['pair_id'], r['fold_id']))
    G = np.stack([r.pop('gains') for r in rows])
    meta = pl.DataFrame(rows).with_columns(
        eligible=(pl.col('imbalance') <= MAX_IMBALANCE) & pl.col('auroc').is_finite())
    meta.write_parquet(dest / 'classifiers.parquet')
    gains = pl.DataFrame(G, schema=cols).with_columns(classifier_index=pl.arange(0, len(rows)))
    gains.write_parquet(dest / 'gains.parquet')
    json.dump(skipped, open(dest / 'skipped.json', 'w'))
    json.dump(dict(setting=setting, batch=batch, rows_all=n_all, rows_t1_t3=t13.height, pairs=len(pairs), folds=n_folds,
                   classifiers=len(rows), eligible=int(meta['eligible'].sum()), seconds=time.time() - t0,
                   features_sha256=report['features_sha256'], specification_sha256=report['specification_sha256'],
                   t4_rows_used=0, max_imbalance=MAX_IMBALANCE), open(dest / 'done.json', 'w'), indent=1)
    print(setting, batch, n_folds, 'folds', time.time() - t0, 's', flush=True)


# ---------------------------------------------------------------- rank
def stage_rank():
    for setting in SETTINGS:
        s = setting.replace(':', '-')
        tot, n_cls, per_batch, aurocs = {}, 0, {}, []
        for batch in BATCHES:
            d = OUT / 'importance' / s / batch
            meta = pl.read_parquet(d / 'classifiers.parquet')
            g = pl.read_parquet(d / 'gains.parquet').drop('classifier_index')
            elig = meta['eligible'].to_numpy()
            v = g.to_numpy()[elig].sum(axis=0)
            n_cls += int(elig.sum())
            aurocs.extend(meta.filter('eligible')['auroc'].to_list())
            per_batch[batch] = set(g.columns)
            for f, x in zip(g.columns, v):
                tot[f] = tot.get(f, 0.0) + float(x)
        rank = pl.DataFrame({'feature': list(tot), 'importance_sum': list(tot.values())}).sort(
            ['importance_sum', 'feature'], descending=[True, False]).with_columns(rank=pl.arange(1, len(tot) + 1))
        rank = rank.with_columns(n_batches=pl.col('feature').map_elements(lambda f: sum(f in per_batch[b] for b in BATCHES), return_dtype=pl.Int64))
        rank.write_csv(OUT / f'ranking-{s}.csv')
        json.dump(dict(setting=setting, eligible_inner_classifiers=n_cls, median_inner_auroc=float(np.median(aurocs)),
                       features=rank.height), open(OUT / f'ranking-{s}.json', 'w'), indent=1)
        print(setting, 'eligible inner classifiers', n_cls, 'median inner AUROC', float(np.median(aurocs)), 'features', rank.height)
        print(rank.head(15))


def subsets_for(setting, batch_features, rng_key):
    """(K, selection, features) for one feature universe; K < number of available features."""
    s = setting.replace(':', '-')
    ranked = pl.read_csv(OUT / f'ranking-{s}.csv')['feature'].to_list()
    avail = set(batch_features)
    ranked_avail = [f for f in ranked if f in avail]
    n = len(batch_features)
    out = []
    for K in KS:
        if K >= n:
            continue
        out.append((K, 'top', ranked_avail[:K]))
        for r in range(N_RANDOM):
            rng = np.random.default_rng([rng_key, K, r])
            out.append((K, f'rand{r:02d}', sorted(rng.choice(sorted(batch_features), size=K, replace=False).tolist())))
    return out


# ---------------------------------------------------------------- cache
def cache_path(model, batch):
    return CACHE / model / f'{batch}.arrow'


def stage_cache(setting, batch):
    model, _ = SETTINGS[setting]
    p = cache_path(model, batch)
    if p.exists():
        print('cached', p); return
    frame, spec, report = load(model, batch)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix('.tmp')
    frame.write_ipc(tmp, compression='uncompressed')
    json.dump(dict(spec=spec, features_sha256=report['features_sha256'], specification_sha256=report['specification_sha256'],
                   rows=frame.height), open(p.with_suffix('.json'), 'w'))
    tmp.rename(p)
    print('cached', p, frame.shape, flush=True)


# ---------------------------------------------------------------- pa
_FRAME = None


def _init_frame(path):
    global _FRAME
    _FRAME = pl.read_ipc(path, memory_map=True)


def _pa_job(job):
    from prot_loc_benchmark.workflows.evaluations import score_pa
    setting, batch, K, sel, feats = job
    _, channel = SETTINGS[setting]
    dest = OUT / 'pa' / setting.replace(':', '-') / f'K{K:03d}' / sel / batch
    if (dest / 'scores.parquet').exists():
        return dest, 'exists', 0
    tmp = dest.parent / (dest.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    t0 = time.time()
    try:
        score_pa(_FRAME, {channel: feats}, tmp, workers=1, model=SETTINGS[setting][0])
        json.dump(dict(features=feats, K=K, selection=sel), open(tmp / 'subset.json', 'w'))
        tmp.rename(dest)
        return dest, 'ok', time.time() - t0
    except Exception:
        return dest, traceback.format_exc()[-800:], time.time() - t0


def stage_pa(setting, batch, workers, limit=None):
    model, channel = SETTINGS[setting]
    stage_cache(setting, batch)
    meta = json.load(open(cache_path(model, batch).with_suffix('.json')))
    feats = meta['spec']['channels'][channel]
    jobs = [(setting, batch, K, sel, f) for K, sel, f in subsets_for(setting, feats, SETTING_KEY[setting])]
    if limit:
        jobs = jobs[:limit]
    for j in jobs:
        (OUT / 'pa' / setting.replace(':', '-') / f'K{j[2]:03d}' / j[3]).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with _ctx().Pool(workers, initializer=_init_frame, initargs=(str(cache_path(model, batch)),)) as pool:
        for dest, status, secs in pool.imap_unordered(_pa_job, jobs):
            print(f'{time.time() - t0:8.0f}s {secs:6.0f}s {status[:300]} {dest}', flush=True)


# ---------------------------------------------------------------- hpa
def _hpa_job(job):
    from prot_loc_benchmark.workflows.evaluations import score_hpa
    setting, K, sel, feats = job
    _, channel = SETTINGS[setting]
    dest = OUT / 'hpa' / setting.replace(':', '-') / f'K{K:03d}-{sel}'
    if (dest / 'display.csv').exists():
        return dest, 'exists'
    tmp = dest.parent / (dest.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    try:
        score_hpa(_FRAME, {channel: feats}, WT / 'annotations/hpa_gene_localization_table.parquet', tmp, reliability=1.0, workers=1)
        json.dump(dict(features=feats, K=K, selection=sel), open(tmp / 'subset.json', 'w'))
        tmp.rename(dest)
        return dest, 'ok'
    except Exception:
        return dest, traceback.format_exc()[-800:]


def stage_hpa(workers, pooled_dir=None):
    from prot_loc_benchmark.workflows.features import load_artifact
    pooled_override = (
        Path(pooled_dir)
        if pooled_dir is not None
        else (Path(os.environ['MISLOCUS_POOLED_DIR']) if os.environ.get('MISLOCUS_POOLED_DIR') else None)
    )
    for setting, (model, channel) in SETTINGS.items():
        p = CACHE / 'pooled' / f'{model}.arrow'
        model_pooled = (pooled_override / model) if pooled_override is not None else None
        if model_pooled is not None and (model_pooled / 'feature-spec.json').is_file():
            frame, spec, _ = load_artifact(model_pooled / 'features.parquet', model_pooled / 'feature-spec.json')
            feats = spec['channels'][channel]
        else:
            parquet_path = (
                (model_pooled / 'features.parquet')
                if (model_pooled is not None and (model_pooled / 'features.parquet').is_file())
                else (R002 / 'pooled' / model / 'features.parquet')
            )
            frame = pl.read_parquet(parquet_path)
            batch_specs = [json.loads((WT / 'configs/analysis/specs' / model / f'{b}.json').read_text()) for b in BATCHES]
            common = set.intersection(*(set(s['channels'][channel]) for s in batch_specs))
            feats = sorted(common & set(frame.columns))
            if not feats:
                raise ValueError(f'Empty common HPA feature intersection for {setting}')
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            frame.write_ipc(p, compression='uncompressed')
        jobs = [(setting, K, sel, f) for K, sel, f in subsets_for(setting, feats, 100 + SETTING_KEY[setting])]
        (OUT / 'hpa' / setting.replace(':', '-')).mkdir(parents=True, exist_ok=True)
        with _ctx().Pool(workers, initializer=_init_frame, initargs=(str(p),)) as pool:
            for dest, status in pool.imap_unordered(_hpa_job, jobs):
                print(status[:300], dest, flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'importance':
        stage_importance(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif cmd == 'rank':
        stage_rank()
    elif cmd == 'cache':
        stage_cache(sys.argv[2], sys.argv[3])
    elif cmd == 'pa':
        stage_pa(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif cmd == 'hpa':
        rest = sys.argv[2:]
        pooled_dir = None
        if '--pooled-dir' in rest:
            idx = rest.index('--pooled-dir')
            pooled_dir = rest[idx + 1]
            del rest[idx:idx + 2]
        stage_hpa(int(rest[0]), pooled_dir=pooled_dir)
