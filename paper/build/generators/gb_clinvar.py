"""Gene-balanced within-gene ClinVar AUROC (mean of per-gene AUROCs over genes with both P/LP and B/LB variants) next to the
comparison-weighted version used in Table 1. Cohort MISLOCUS_CLINICAL_COHORT: all available variants (any_available, default since
2026-11-17) or complete pairs (complete_pair_any, the earlier analysis, kept as sensitivity). Stars: two-sided within-gene
permutation p (2000 draws, seed 0), BH over the settings of Tables 2 and 4 per task and statistic, from
runs/issue-39/clinical-align/clinvar-wg.csv (scripts/paper_build/clinvar_wg.py, clinical-align 2026-11-17; formerly a
one-sided unadjusted p). Patches figures/rebuttal_v2/supp-gene-balanced.tex with one extra column per task: weighted / gene-balanced.
Usage: python gb_clinvar.py [--write]
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import csv, os, sys
import numpy as np
import polars as pl
REP = WORK + 'runs/issue-28/reports/main/'
F = WORK + 'mislocus_preprint/figures/rebuttal_v2/'
t1 = list(csv.DictReader(open(F + 'table1.csv')))
COHORT = os.environ.get('MISLOCUS_CLINICAL_COHORT', 'any_available')
ALIGN = {(r['task'], r['representation'], r['channel']): r for r in
         pl.read_csv(WORK + 'runs/issue-39/clinical-align/clinvar-wg.csv').filter(
             (pl.col('family') == 'main') & (pl.col('predictor') == 'clinvar') & (pl.col('cohort') == COHORT)).iter_rows(named=True)}


def groups(df):
    out = []
    for _, s in sorted(df.group_by('gene'), key=lambda kv: kv[0]):  # fixed gene order: deterministic permutations
        y = s['y'].to_numpy(); v = s['mean_score'].to_numpy()
        if y.min() != y.max():
            out.append((y, v))
    return out


def stats(gs):
    per, c, t = [], 0.0, 0.0
    for y, v in gs:
        d = v[y == 1][:, None] - v[y == 0][None, :]
        cc = (d > 0).sum() + 0.5 * (d == 0).sum()
        per.append(cc / d.size); c += cc; t += d.size
    return c / t, float(np.mean(per))


res = {}
for task in ['xgb', 'pa']:
    cl = pl.read_parquet(REP + f'{task}/clinical-alleles.parquet').filter((pl.col('predictor') == 'clinvar') & (pl.col('cohort') == COHORT))
    cl = cl.filter(pl.col('coarse_label').is_in(['Pathogenic', 'Benign'])).with_columns(
        gene=pl.col('allele').str.split('_').list.first(), y=(pl.col('coarse_label') == 'Pathogenic').cast(pl.Int8))
    for r in t1:
        if task == 'pa' and r['setting'] == 'Intensity GFP':
            res[(task, r['setting'])] = 'nm'; continue
        d = cl.filter((pl.col('representation') == r['representation']) & (pl.col('channel') == r['channel'])).drop_nulls('mean_score')
        gs = groups(d)
        if not gs:
            continue
        w, m = stats(gs)
        a = ALIGN[(task, r['representation'], r['channel'])]
        assert abs(a['w'] - w) < 1e-12 and abs(a['m'] - m) < 1e-12, (task, r['setting'])
        ref = r.get(f'{task}_clinvar_score_within_AUROC')
        res[(task, r['setting'])] = dict(w=w, pw=a['q_w'], m=m, pm=a['q_m'],
                                         genes=len(gs), ref=float(ref) if ref not in (None, '', 'nan') else np.nan)
        x = res[(task, r['setting'])]
        print(f"{task} {r['setting']}: weighted {w:.3f} (Table 1 {x['ref']:.3f}) q={x['pw']:.3f} | gene-balanced {m:.3f} q={x['pm']:.3f} | genes {len(gs)}", flush=True)

with open(WORK + 'runs/issue-28/gb-clinvar.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['task', 'setting', 'weighted', 'q_weighted', 'gene_balanced', 'q_gene_balanced', 'genes'])
    for (task, s), x in res.items():
        if x != 'nm':
            w.writerow([task, s, x['w'], x['pw'], x['m'], x['pm'], x['genes']])

if '--write' in sys.argv:
    def cell(task, s):
        alias = {'Intensity context': 'Morphology-only', 'Morphology-only': 'Intensity context'}
        x = res.get((task, s), res.get((task, alias.get(s, s))))
        if x is None:
            return '--'
        if x == 'nm':
            return 'n/m'
        star = lambda p: '$^{*}$' if p < 0.05 else ''
        return f"{x['w']:.2f}{star(x['pw'])} / {x['m']:.2f}{star(x['pm'])}"
    p = F + 'supp-gene-balanced.tex'
    L = open(p).read().split('\n')
    for i, line in enumerate(L):
        if line.startswith('\\begin{tabular}{l|rrrrr|rrrrr}'):
            L[i] = '\\begin{tabular}{l|rrrrrr|rrrrrr}'
        elif line.startswith(' & \\multicolumn{5}{c|}{XGBoost}'):
            L[i] = ' & \\multicolumn{6}{c|}{XGBoost} & \\multicolumn{6}{c}{PA} \\\\'
        elif line.startswith('\\cmidrule(lr){2-6}'):
            L[i] = '\\cmidrule(lr){2-7} \\cmidrule(lr){8-13}'
        elif line.startswith('Setting & Pooled hits') and 'ClinVar wg' not in line:
            c = line.rstrip()[:-2].rstrip().split(' & ')
            L[i] = ' & '.join(c[:6] + ['ClinVar wg w/gb'] + c[6:] + ['ClinVar wg w/gb']) + ' \\\\'
        elif line.startswith('\\multicolumn{11}'):
            L[i] = line.replace('\\multicolumn{11}', '\\multicolumn{13}')
        elif line.rstrip().endswith('\\\\') and ' & ' in line and not line.startswith(('\\', ' &')):
            c = line.rstrip()[:-2].rstrip().split(' & ')
            if len(c) == 11:
                s = c[0].replace('\\&', '&')
                L[i] = ' & '.join(c[:6] + [cell('xgb', s)] + c[6:] + [cell('pa', s)]) + ' \\\\'
            elif len(c) == 13:  # columns already present: refresh them
                s = c[0].replace('\\&', '&')
                c[6], c[12] = cell('xgb', s), cell('pa', s)
                L[i] = ' & '.join(c) + ' \\\\'
    open(p, 'w').write('\n'.join(L))
    print('patched', p)
