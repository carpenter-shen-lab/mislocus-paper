"""Intensity-control table (supp-track3, tab:rebuttal_track3): within-gene ClinVar column and the standard variant set (issue #39).

1. ClinVar column: the hit-call F1 and one-sided Fisher p_BH of the #28 builder are replaced by the within-gene ClinVar AUROC of
   the continuous score and its BH-adjusted within-gene permutation p (2000 draws, seed 0), the metric used everywhere else in the
   paper, on each row's own variant set (all available variants of the condition: unmatched, GFP-matched, random subset,
   four-channel matched). BH runs over the settings of each condition's report set, as the reports do.
2. CellProfiler intensity-feature removal rows (report set t3-plan2): that report set scores only CellProfiler, so its shared
   set has 981 XGBoost variants (EMD_Pro183His, which MorphEM, DINOv3, Cytoself and SC frozen 3ch do not score, is included).
   The rows are recomputed on the paper's standard set (the 980 XGBoost / 993 PA variants of Table 1): n, hit rate, gene-balanced
   hit rate with gene-bootstrap CI (gene_balanced.balanced_means, 2000 resamples, seed 0, as the reports), gene-balanced score
   (PA mAP_norm floored at 0 per variant, as every other PA score) and the ClinVar column.
Every recomputed cell is first checked against the published cell on the report's own variant set.
Usage: python track3_rows.py FIG_DIR      (rewrites supp-track3.tex and supp-track3.csv in place)
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import csv
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'paper/items'))
import paper_tables as T  # noqa: E402
from prot_loc_benchmark.benchmark import gene_balanced as gb  # noqa: E402
from prot_loc_benchmark.benchmark.clinical_cohort import cohort_statistics  # noqa: E402

FIG = Path(sys.argv[1])
REP = (WORK + 'runs/issue-28/reports')
STD = {t: set(pl.read_parquet(REP / f'main/{t}/allele_summary.parquet').filter(
    (pl.col('cohort') == 'any_available') & (pl.col('representation') == 'subcell_finetuned_vit'))['allele']) for t in ('xgb', 'pa')}
assert (len(STD['xgb']), len(STD['pa'])) == (980, 993)


def summary(rs, task, keep=None):
    s = pl.read_parquet(REP / rs / task / 'allele_summary.parquet').filter(pl.col('cohort') == 'any_available')
    return s.filter(pl.col('allele').is_in(list(keep))) if keep else s


def gm_hit_ci(s, rep, ch):
    """Gene-balanced hit rate and gene-bootstrap CI of one setting (columns: every setting of the report, as 27_gene_balanced)."""
    w = s.pivot(on=['representation', 'channel'], index='allele', values='hit', aggregate_function='first').sort('allele')
    cols = [c for c in w.columns if c != 'allele']
    key = [c for c in cols if c in (f'{{"{rep}","{ch}"}}', f'("{rep}", "{ch}")', f'{rep}_{ch}')]
    if not key:   # polars names multi-column pivots as {"rep","ch"}
        key = [c for c in cols if rep in c and ch in c and c.replace(rep, '').replace(ch, '').strip('{}"(), _') == '']
    assert len(key) == 1, (rep, ch, cols[:5])
    v = w.select(cols).fill_null(False).cast(pl.Float64).to_numpy()
    genes = gb.gene_from_allele(w['allele'].to_numpy())
    r = gb.balanced_means(v, genes, ks=(), n_boot=2000, seed=0)['gene_macro']
    i = cols.index(key[0])
    return float(r['estimate'][i]), float(r['boot_lo'][i]), float(r['boot_hi'][i])


def cells(rs, task, rep, ch, keep=None):
    s = summary(rs, task, keep)
    d = s.filter((pl.col('representation') == rep) & (pl.col('channel') == ch))
    if d.height == 0:
        return None
    sc = d.with_columns(m=pl.col('mean_score').clip(0) if task == 'pa' else pl.col('mean_score'),
                        g=pl.col('allele').str.split('_').list.first())
    est, lo, hi = gm_hit_ci(s, rep, ch)
    return dict(n=d.height, hit_rate=float(d['hit'].mean()), gm=est, gm_lo=lo, gm_hi=hi,
                score=float(sc.group_by('g').agg(pl.col('m').mean())['m'].mean()))


CV = {}


def fmt_q(q):
    """T.fmt_p, except that a value that rounds to 0.001 prints as 0.001 rather than 1.0 x 10^-3."""
    out = T.fmt_p(q)
    return '0.001' if out == '$1.0\\times10^{-3}$' else out


def clinvar(rs, task, rep, ch, keep=None):
    k = (rs, task, bool(keep))
    if k not in CV:
        a = pl.read_parquet(REP / rs / task / 'clinical-alleles.parquet')
        if keep:
            a = a.filter(pl.col('allele').is_in(list(keep)))
        settings = list(a.select('representation', 'channel').unique(maintain_order=True).iter_rows())
        _, w = cohort_statistics(a, task, 'any_available', settings, ['clinvar'])
        CV[k] = {(r['representation'], r['channel']): r for r in w.iter_rows(named=True)}
    r = CV[k].get((rep, ch))
    return (r['stratified_AUROC'], r['stratified_AUROC_perm_p'], r['stratified_AUROC_perm_q']) if r else (None, None, None)


rows = list(csv.DictReader(open(FIG / 'supp-track3.csv')))
tex = (FIG / 'supp-track3.tex').read_text().split('\n')
by_key, cur = {}, None
for i, line in enumerate(tex):
    c = [x.strip() for x in line.rstrip().rstrip('\\').rstrip().split(' & ')]
    if len(c) == 14:
        if c[0] == 'Setting':
            continue
        cur = c[0] or cur
        by_key[(cur, c[1])] = i
n_checked = 0
for r in rows:
    name = T.tex_escape(r['setting'])
    i = by_key[(name, r['condition'])]
    c = [x.strip() for x in tex[i].rstrip().rstrip('\\').rstrip().split(' & ')]
    plan2 = r['report_set'] == 't3-plan2'
    for task, off in (('xgb', 2), ('pa', 8)):
        if c[off] == '--':
            continue
        if plan2:
            own = cells(r['report_set'], task, r['representation'], r['channel'])
            # the published cells (the report's own 981-variant XGB set, PA unfloored) must be reproduced first
            unfl = summary(r['report_set'], task).filter((pl.col('representation') == r['representation']) & (pl.col('channel') == r['channel'])).with_columns(
                g=pl.col('allele').str.split('_').list.first()).group_by('g').agg(pl.col('mean_score').mean())['mean_score'].mean()
            assert [c[off], c[off + 1], c[off + 2], c[off + 3]] == [str(own['n']), f"{100 * own['hit_rate']:.1f}",
                                                                   T.fmt_ci_pct(own['gm'], own['gm_lo'], own['gm_hi']), T.fmt_num(unfl)], (r['setting'], task, c[off:off + 4])
            new = cells(r['report_set'], task, r['representation'], r['channel'], STD[task])
            c[off:off + 4] = [str(new['n']), f"{100 * new['hit_rate']:.1f}", T.fmt_ci_pct(new['gm'], new['gm_lo'], new['gm_hi']), T.fmt_num(new['score'])]
            r.update({f'{task}_n': new['n'], f'{task}_hit_rate': new['hit_rate'], f'{task}_hit_rate_gene_macro': new['gm'],
                      f'{task}_hit_rate_gene_macro_lo': new['gm_lo'], f'{task}_hit_rate_gene_macro_hi': new['gm_hi'], f'{task}_score_gene_macro': new['score']})
            auc, p, q = clinvar(r['report_set'], task, r['representation'], r['channel'], STD[task])
        else:
            auc, p, q = clinvar(r['report_set'], task, r['representation'], r['channel'])
            ref = r.get(f'{task}_clinvar_score_within_AUROC')
            if ref not in (None, '', 'nan'):
                assert abs(float(ref) - auc) < 1e-12, (r['setting'], task, ref, auc)   # = table1_frame all-variant value
                n_checked += 1
        c[off + 4], c[off + 5] = T.fmt_num(auc, 2), fmt_q(q)
        r.update({f'{task}_clinvar_wg_AUROC': auc, f'{task}_clinvar_wg_p': p, f'{task}_clinvar_wg_q': q})
    tex[i] = ' & '.join(c) + ' \\\\'
head = [k for k, line in enumerate(tex) if line.startswith('Setting & Control')]
assert len(head) == 1 and tex[head[0]].count('ClinVar $F_1$ & $p_\\text{BH}$') == 2, tex[head[0]] if head else 'no header'
tex[head[0]] = tex[head[0]].replace('ClinVar $F_1$ & $p_\\text{BH}$', 'ClinVar$_\\text{wg}$ & $p_\\text{BH}$')
(FIG / 'supp-track3.tex').write_text('\n'.join(tex))
fields = list(rows[0].keys()) + [k for k in rows[-1] if k not in rows[0]]
for r in rows:
    for k in fields:
        r.setdefault(k, '')
with open(FIG / 'supp-track3.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()
    w.writerows(rows)
print(f'supp-track3: within-gene ClinVar column for {len(rows)} rows ({n_checked} checked against table1_frame), '
      f'feature-removal rows on the 980/993 standard set')
