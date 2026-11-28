"""Clip PA mAP_norm at 0 in table1a.tex and supp-track3.tex (gene-macro mAP column). Verifies unclipped reproduction first."""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import csv, re, sys
import numpy as np
import polars as pl
F = WORK + 'mislocus_preprint/figures/rebuttal_v2/'
R6 = WORK + 'runs/issue-4/plan6b/reports/'
SRC = {'t3-base': WORK + 'runs/issue-28/reports/main/pa/allele_summary.parquet',
       't3-gfp': R6 + 'gfp/pa-any_complete_pair/allele_summary.parquet',
       't3-gfp_size': R6 + 'gfp_size/pa-any_complete_pair/allele_summary.parquet',
       't3-4ch': R6 + '4ch/pa-any_complete_pair/allele_summary.parquet'}
cache = {}


def gm(src, rep, ch, clip):
    if src not in cache:
        cache[src] = pl.read_parquet(src).filter(pl.col('cohort') == 'any_available').with_columns(gene=pl.col('allele').str.split('_').list.first())
    d = cache[src].filter((pl.col('representation') == rep) & (pl.col('channel') == ch)).drop_nulls('mean_score')
    v = d['mean_score'].to_numpy()
    if clip:
        v = np.clip(v, 0, None)
    return pl.DataFrame({'g': d['gene'], 'v': v}).group_by('g').agg(pl.col('v').mean())['v'].mean()


rows = list(csv.DictReader(open(F + 'supp-track3.csv')))
ok, new = True, {}
for r in rows:
    if r['report_set'] not in SRC or r.get('pa_available') not in ('True', 'true') or r['pa_score_gene_macro'] in ('', 'nan'):
        continue
    u = gm(SRC[r['report_set']], r['representation'], r['channel'], False)
    if abs(u - float(r['pa_score_gene_macro'])) > 1e-6:
        print('MISMATCH', r['report_set'], r['setting'], u, r['pa_score_gene_macro']); ok = False; continue
    new[(r['condition'], r['setting'])] = (float(r['pa_score_gene_macro']), gm(SRC[r['report_set']], r['representation'], r['channel'], True))
print('reproduced' if ok else 'some mismatches', len(new))
for k, (a, b) in new.items():
    print(k, f'{a:.3f} -> {b:.3f}')
if '--write' not in sys.argv:
    sys.exit()
# supp-track3.tex: rows are "Setting & condition & ..." with continuation rows " & condition & ..."; mAP_gm is the 4th-from-last cell
lines, cur = open(F + 'supp-track3.tex').read().split('\n'), None
for i, line in enumerate(lines):
    if not line.rstrip().endswith('\\\\') or ' & ' not in line:
        continue
    cells = line.rstrip()[:-2].rstrip().split(' & ')
    if cells[0].strip():
        cur = cells[0].strip().replace('\\&', '&')
    key = (cells[1].strip(), cur)
    if key in new and cells[-3] != '--':
        a, b = new[key]
        assert cells[-3] == f'{a:.3f}', (key, cells[-3], a)
        cells[-3] = f'{b:.3f}'
        lines[i] = ' & '.join(cells) + ' \\\\'
open(F + 'supp-track3.tex', 'w').write('\n'.join(lines))
# table1a.tex: PA mAP_gm is the 8th cell from the end (Score, Pooled, GM, Ctrl, +/9, Prec, AUROC)
t1 = {r['setting']: r for r in csv.DictReader(open(F + 'table1.csv'))}
old = {r['setting']: r for r in csv.DictReader(open(F + 'table1.unclipped-pa.csv'))}
lines = open(F + 'table1a.tex').read().split('\n')
for i, line in enumerate(lines):
    if not line.rstrip().endswith('\\\\') or ' & ' not in line:
        continue
    cells = line.rstrip()[:-2].rstrip().split(' & ')
    s = cells[0].strip().replace('\\&', '&')
    if s in t1 and t1[s]['pa_score_gene_macro'] not in ('', 'nan'):
        assert cells[-7] == f"{float(old[s]['pa_score_gene_macro']):.3f}", (s, cells[-7])
        cells[-7] = f"{float(t1[s]['pa_score_gene_macro']):.3f}"
        lines[i] = ' & '.join(cells) + ' \\\\'
    elif s == 'Intensity GFP':
        cells[-7:] = ['n/m'] * 7
        lines[i] = ' & '.join(cells) + ' \\\\'
open(F + 'table1a.tex', 'w').write('\n'.join(lines))
print('written')
