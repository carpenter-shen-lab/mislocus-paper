"""Recompute PA summary scores with per-variant mAP_norm floored at 0, and write them into the paper's Table 1 CSVs.

Score = mean over variants of max(mAP_norm, 0), pooled and gene-balanced (gene macro), gene bootstrap 2000 draws, seed 0
(multinomial gene weights, as for HPA). Rank-based metrics (expert AUROC/AP, within-gene ClinVar) keep the unclipped
score, which clipping would only tie. The intensity-only GFP baseline is a single feature; retrieval by cosine
similarity of 1-D profiles is degenerate, so its PA entries are marked not meaningful.
Usage: python clip_pa_tables.py [--check] [--write]
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import csv, shutil, sys
import numpy as np
import polars as pl
B = WORK + 'runs/issue-28/'
F = WORK + 'mislocus_preprint/figures/rebuttal_v2/'
s = pl.read_parquet(B + 'reports/main/pa/allele_summary.parquet').filter(pl.col('cohort') == 'any_available')
s = s.with_columns(gene=pl.col('allele').str.split('_').list.first())


def summarise(rep, ch, clip, n_boot=2000, seed=0):
    d = s.filter((pl.col('representation') == rep) & (pl.col('channel') == ch)).drop_nulls('mean_score')
    v = d['mean_score'].to_numpy()
    if clip:
        v = np.clip(v, 0, None)
    genes = d['gene'].to_numpy()
    ug, inv = np.unique(genes, return_inverse=True)
    gsum = np.bincount(inv, weights=v); gcnt = np.bincount(inv)
    gmean = gsum / gcnt
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=n_boot).astype(float)
    macro_b = (w @ gmean) / w.sum(1)
    pooled_b = (w @ gsum) / (w @ gcnt)
    return dict(gm=gmean.mean(), gm_lo=np.percentile(macro_b, 2.5), gm_hi=np.percentile(macro_b, 97.5),
                pooled=v.mean(), pooled_lo=np.percentile(pooled_b, 2.5), pooled_hi=np.percentile(pooled_b, 97.5))


rows = list(csv.DictReader(open(F + 'table1.csv')))
check = []
for r in rows:
    if r.get('pa_available') not in ('True', 'true', '1'):
        continue
    u = summarise(r['representation'], r['channel'], clip=False)
    c = summarise(r['representation'], r['channel'], clip=True)
    check.append((r['setting'], float(r['pa_score_gene_macro']), u['gm'], float(r['pa_score_gene_macro_lo']), u['gm_lo'],
                  float(r['pa_score_pooled']), u['pooled'], c['gm'], c['gm_lo'], c['gm_hi'], c['pooled']))
    r['_clip'] = c
print('| setting | table gm | recomputed gm | table lo | recomputed lo | table pooled | recomputed pooled | CLIPPED gm [CI] | CLIPPED pooled |')
print('|---|---|---|---|---|---|---|---|---|')
for x in check:
    print(f'| {x[0]} | {x[1]:.4f} | {x[2]:.4f} | {x[3]:.3f} | {x[4]:.3f} | {x[5]:.4f} | {x[6]:.4f} | {x[7]:.3f} [{x[8]:.3f}, {x[9]:.3f}] | {x[10]:.3f} |')

if '--write' in sys.argv:
    for fn in ['table1.csv', 'supp-gene-balanced.csv']:
        shutil.copyfile(F + fn, F + fn.replace('.csv', '.unclipped-pa.csv'))
    keys = list(rows[0].keys()); keys.remove('_clip') if '_clip' in keys else None
    for r in rows:
        c = r.pop('_clip', None)
        if c:
            r['pa_score_gene_macro'], r['pa_score_gene_macro_lo'], r['pa_score_gene_macro_hi'] = c['gm'], c['gm_lo'], c['gm_hi']
            r['pa_score_pooled'] = c['pooled']
            if 'pa_score_pooled_lo' in r:
                r['pa_score_pooled_lo'], r['pa_score_pooled_hi'] = c['pooled_lo'], c['pooled_hi']
    with open(F + 'table1.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in keys if k != '_clip']); w.writeheader(); w.writerows(rows)
    # supp-gene-balanced: PA score columns and their ranks
    g = list(csv.DictReader(open(F + 'supp-gene-balanced.csv')))
    for r in g:
        if r['pa_score_pooled'] in ('', 'nan'):
            continue
        c = summarise(r['representation'], r['channel'], clip=True)
        r['pa_score_pooled'], r['pa_score_gene_macro'] = c['pooled'], c['gm']
    for col in ['pa_score_pooled', 'pa_score_gene_macro']:
        vals = sorted([float(r[col]) for r in g if r[col] not in ('', 'nan')], reverse=True)
        for r in g:
            if r[col] not in ('', 'nan'):
                r[col + '_rank'] = float(vals.index(float(r[col])) + 1)
    with open(F + 'supp-gene-balanced.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(g[0].keys())); w.writeheader(); w.writerows(g)
    print('written')
