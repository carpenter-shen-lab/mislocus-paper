#!/usr/bin/env python3
"""Rebuttal #36 (sdcK Q3): fixed-scale vs per-cell-normalized frozen SubCell, pre-declared analyses 2-5.

Input: one ``run_setting_reports.py`` report set (shared hit-cohort support) that contains the
fixed-scale, same-extractor per-cell, released per-cell, CellProfiler ALL/GFP and intensity-only
GFP settings. Cohort: ``any_available`` (Table 1 selection; XGB 980 / PA 993 variants).

* paired differences A - B per task: gene-balanced score (mean over genes of the per-gene mean of the
  per-variant difference, shared variants), gene-balanced and pooled Šidák hit rate, expert
  (L0_author) AUROC; 95% CIs from 2,000 gene-bootstrap resamples (seed 0);
* human labels (#34 round 3, 159 rated held-out pairs, human = 1 clear relocalization): AUROC of the
  per-variant score, and the paired AUROC difference (gene bootstrap);
* intensity reliance: within-gene Spearman correlation (gene-centred scores) with the intensity-only
  GFP score; overlap of gained / lost / kept hits (fixed vs per-cell) with intensity-only GFP hits.
Writes pairs.csv, human.csv, intensity.csv, hits-overlap.csv and summary.json.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host (paper/paths.py); set MISLOCUS_DATA and
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / 'paper'))  # MISLOCUS_WORK (outputs and unreleased inputs)
from paths import WORK, RUN002, WS  # noqa: E402,F401

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

B, SEED = 2000, 0
LABELS = WORK + 'runs/issue-5/labels-frozen-2026-11-10-v2/localization_labels.csv'
HUMAN = WORK + 'runs/issue-34-manual/round3/abundance/pairs-with-abundance.csv'
S = {
    'fixed_vit': ('subcell_fixedscale_rbg_vit', 'EMBED'), 'fixed_mae': ('subcell_fixedscale_rbg_mae', 'EMBED'),
    'percell_vit': ('subcell_frozen_rbg_vit', 'EMBED'), 'percell_mae': ('subcell_frozen_rbg_mae', 'EMBED'),
    'released_vit': ('subcell_portable_rbg_vit', 'EMBED'), 'released_mae': ('subcell_portable_rbg_mae', 'EMBED'),
    'cp_all': ('cellprofiler', 'ALL'), 'cp_gfp': ('cellprofiler', 'GFP'), 'int_gfp': ('intensity_only', 'GFP'),
}
PAIRS = [('fixed_vit', 'percell_vit'), ('fixed_mae', 'percell_mae'), ('fixed_vit', 'released_vit'), ('fixed_mae', 'released_mae'),
         ('percell_vit', 'released_vit'), ('percell_mae', 'released_mae'),
         ('cp_gfp', 'fixed_vit'), ('cp_gfp', 'percell_vit'), ('cp_all', 'fixed_vit'), ('cp_all', 'percell_vit'),
         ('cp_gfp', 'fixed_mae'), ('cp_gfp', 'percell_mae'), ('cp_all', 'fixed_mae'), ('cp_all', 'percell_mae')]


def wide(report: Path, task: str, cohort='any_available') -> pd.DataFrame:
    a = pd.read_parquet(report / task / 'allele_summary.parquet')
    a = a[a.cohort == cohort]
    out = None
    for key, (rep, ch) in S.items():
        x = a[(a.representation == rep) & (a.channel == ch)][['allele', 'mean_score', 'hit']]
        if x.empty:
            continue
        x = x.rename(columns={'mean_score': f's_{key}', 'hit': f'h_{key}'})
        out = x if out is None else out.merge(x, on='allele', how='outer')
    out['gene'] = out.allele.str.split('_').str[0]
    return out


def gene_boot_index(genes, rng):
    return [rng.integers(0, len(genes), len(genes)) for _ in range(B)]


def ci(values):
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def _fast_auc(y, s):
    """Mann-Whitney AUROC with average ranks for ties (equals sklearn roc_auc_score)."""
    from scipy.stats import rankdata
    r = rankdata(s)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _gene_arrays(df, cols, genes):
    by = {g: d for g, d in df.groupby('gene')}
    return [tuple(by[g][c].to_numpy(float) if g in by else np.empty(0) for c in cols) for g in genes]


def auc_by_genes(df, s, y, genes, idx):
    """AUROC on the pooled variants; CI by resampling genes (clusters)."""
    point = roc_auc_score(df[y], df[s])
    arr = _gene_arrays(df, [y, s], genes)
    boots = []
    for i in idx:
        yy = np.concatenate([arr[j][0] for j in i])
        if 0 < yy.sum() < len(yy):
            boots.append(_fast_auc(yy, np.concatenate([arr[j][1] for j in i])))
    return point, np.array(boots)


def paired_auc(df, sa, sb, y, genes, idx):
    pa, pb = roc_auc_score(df[y], df[sa]), roc_auc_score(df[y], df[sb])
    arr = _gene_arrays(df, [y, sa, sb], genes)
    diffs = []
    for i in idx:
        yy = np.concatenate([arr[j][0] for j in i])
        if 0 < yy.sum() < len(yy):
            diffs.append(_fast_auc(yy, np.concatenate([arr[j][1] for j in i]))
                         - _fast_auc(yy, np.concatenate([arr[j][2] for j in i])))
    return pa, pb, np.array(diffs)


def pairs_table(w, task, labels):
    rows = []
    for a, b in PAIRS:
        if f's_{a}' not in w or f's_{b}' not in w:
            continue
        d = w.dropna(subset=[f's_{a}', f's_{b}']).copy()
        d['diff'] = d[f's_{a}'] - d[f's_{b}']
        d['hdiff'] = d[f'h_{a}'].astype(float) - d[f'h_{b}'].astype(float)
        g = d.groupby('gene').agg(diff=('diff', 'mean'), hdiff=('hdiff', 'mean'), sa=(f's_{a}', 'mean'), sb=(f's_{b}', 'mean'))
        genes = g.index.to_numpy()
        rng = np.random.default_rng(SEED)
        idx = gene_boot_index(genes, rng)
        bd = np.array([g['diff'].to_numpy()[i].mean() for i in idx])
        bh = np.array([g['hdiff'].to_numpy()[i].mean() for i in idx])
        row = dict(task=task, a=a, b=b, n_variants=len(d), n_genes=len(genes),
                   score_a=float(g.sa.mean()), score_b=float(g.sb.mean()),
                   score_diff=float(g['diff'].mean()), score_diff_lo=ci(bd)[0], score_diff_hi=ci(bd)[1],
                   hit_rate_a=float(d[f'h_{a}'].mean()), hit_rate_b=float(d[f'h_{b}'].mean()),
                   hit_diff_gene_macro=float(g['hdiff'].mean()), hit_diff_lo=ci(bh)[0], hit_diff_hi=ci(bh)[1],
                   hits_a=int(d[f'h_{a}'].sum()), hits_b=int(d[f'h_{b}'].sum()))
        lab = d.merge(labels, on='allele', how='inner')
        if lab.L0_author.nunique() == 2:
            lgenes = np.array(sorted(lab.gene.unique()))
            lidx = gene_boot_index(lgenes, np.random.default_rng(SEED))
            pa, pb, dd = paired_auc(lab, f's_{a}', f's_{b}', 'L0_author', lgenes, lidx)
            row.update(expert_n=len(lab), expert_pos=int(lab.L0_author.sum()), expert_auc_a=pa, expert_auc_b=pb,
                       expert_auc_diff=pa - pb, expert_auc_diff_lo=ci(dd)[0], expert_auc_diff_hi=ci(dd)[1],
                       expert_ap_a=float(average_precision_score(lab.L0_author, lab[f's_{a}'])),
                       expert_ap_b=float(average_precision_score(lab.L0_author, lab[f's_{b}'])))
        rows.append(row)
    return rows


def human_table(w, task, human):
    d = w.merge(human[['allele', 'human']], on='allele', how='inner')
    genes = np.array(sorted(d.gene.unique()))
    idx = gene_boot_index(genes, np.random.default_rng(SEED))
    rows = []
    for key in S:
        if f's_{key}' not in d:
            continue
        x = d.dropna(subset=[f's_{key}'])
        p, bs = auc_by_genes(x, f's_{key}', 'human', genes, idx) if x.human.nunique() == 2 else (np.nan, np.array([np.nan]))
        rows.append(dict(task=task, setting=key, n=len(x), pos=int(x.human.sum()), auroc=float(p), lo=ci(bs)[0], hi=ci(bs)[1],
                         ap=float(average_precision_score(x.human, x[f's_{key}'])),
                         hits=int(x[f'h_{key}'].sum()), hits_pos=int((x[f'h_{key}'] & (x.human == 1)).sum())))
    for a, b in [('fixed_vit', 'percell_vit'), ('fixed_mae', 'percell_mae'), ('fixed_vit', 'released_vit'), ('fixed_mae', 'released_mae')]:
        x = d.dropna(subset=[f's_{a}', f's_{b}'])
        pa, pb, dd = paired_auc(x, f's_{a}', f's_{b}', 'human', genes, idx)
        rows.append(dict(task=task, setting=f'{a} - {b}', n=len(x), pos=int(x.human.sum()), auroc=pa - pb, lo=ci(dd)[0], hi=ci(dd)[1]))
    return rows


def intensity_tables(w, task):
    rows, overlap = [], []
    w = w.copy()
    for key in S:
        if f's_{key}' in w:
            w[f'c_{key}'] = w[f's_{key}'] - w.groupby('gene')[f's_{key}'].transform('mean')
    genes = np.array(sorted(w.gene.unique()))
    idx = gene_boot_index(genes, np.random.default_rng(SEED))
    for fam in ('vit', 'mae'):
        res = {}
        for kind in ('fixed', 'percell', 'released'):
            key = f'{kind}_{fam}'
            d = w.dropna(subset=[f'c_{key}', 'c_int_gfp'])
            res[kind] = float(spearmanr(d[f'c_{key}'], d['c_int_gfp']).statistic)
            rows.append(dict(task=task, setting=key, n=len(d), within_gene_spearman_vs_intensity_gfp=res[kind]))
        boots = []
        arr = _gene_arrays(w.dropna(subset=[f'c_fixed_{fam}', f'c_percell_{fam}', 'c_int_gfp']),
                           [f'c_fixed_{fam}', f'c_percell_{fam}', 'c_int_gfp'], genes)
        for i in idx:
            f_, p_, g_ = (np.concatenate([arr[j][k] for j in i]) for k in range(3))
            boots.append(spearmanr(f_, g_).statistic - spearmanr(p_, g_).statistic)
        rows.append(dict(task=task, setting=f'fixed_{fam} - percell_{fam}', n=None,
                         within_gene_spearman_vs_intensity_gfp=res['fixed'] - res['percell'],
                         lo=ci(np.array(boots))[0], hi=ci(np.array(boots))[1]))
        d = w.dropna(subset=[f'h_fixed_{fam}', f'h_percell_{fam}', 'h_int_gfp'])
        hf, hp, hi = d[f'h_fixed_{fam}'].astype(bool), d[f'h_percell_{fam}'].astype(bool), d['h_int_gfp'].astype(bool)
        for name, m in (('gained (fixed only)', hf & ~hp), ('lost (per-cell only)', ~hf & hp), ('kept (both)', hf & hp),
                        ('all fixed hits', hf), ('all per-cell hits', hp), ('all variants', hf | ~hf)):
            overlap.append(dict(task=task, family=fam, group=name, n=int(m.sum()),
                                intensity_gfp_hits=int((m & hi).sum()),
                                fraction_intensity_gfp_hit=float((m & hi).sum() / m.sum()) if m.sum() else np.nan))
    return rows, overlap


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--alias', nargs=3, action='append', default=[], metavar=('KEY', 'REP', 'CHANNEL'),
                    help='override a setting key (dry runs on other report sets)')
    a = ap.parse_args()
    for key, rep, ch in a.alias:
        S[key] = (rep, ch)
    a.output.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(LABELS)[['allele', 'L0_author']].dropna()
    labels['L0_author'] = labels.L0_author.astype(int)
    human = pd.read_csv(HUMAN)
    P, H, I, O = [], [], [], []
    for task in ('xgb', 'pa'):
        w = wide(a.report, task)
        P += pairs_table(w, task, labels)
        H += human_table(w, task, human)
        i, o = intensity_tables(w, task)
        I += i
        O += o
    for name, rows in (('pairs', P), ('human', H), ('intensity', I), ('hits-overlap', O)):
        pd.DataFrame(rows).to_csv(a.output / f'{name}.csv', index=False)
    summary = {'cohort': 'any_available', 'bootstrap': {'B': B, 'seed': SEED, 'unit': 'gene'},
               'pairs': P, 'human': H, 'intensity': I, 'hits_overlap': O}
    (a.output / 'summary.json').write_text(json.dumps(summary, indent=1, default=float) + '\n')
    print(pd.DataFrame(P)[['task', 'a', 'b', 'score_a', 'score_b', 'score_diff', 'score_diff_lo', 'score_diff_hi',
                           'hit_rate_a', 'hit_rate_b']].to_string())


if __name__ == '__main__':
    main()
