#!/usr/bin/env python3
"""Issue #33: all-gene channel-grid table on the paper's Table 1 standard (#28), from a run_setting_reports.py set.

Cohort and metrics (as #28 Table 1 with its 2026-11-15 PA floor and gene-balanced ClinVar additions):
* scores on all available variants (any_available): gene-balanced mean (mean within reference gene, then over genes)
  of XGB mean T4 AUROC and of PA mAP_norm floored at 0 per variant; 95% CI from 2,000 multinomial gene-bootstrap
  draws (seed 0), as runs/issue-28/clip_pa_tables.py;
* Šidák hits (any_available) with gene-macro hit rate [CI] and the pooled control hit rate (from setting_table.py);
* ClinVar within gene on complete pairs (complete_pair_any): comparison-weighted AUROC (Table 1) and gene-balanced
  AUROC (mean of per-gene AUROCs), each with a within-gene permutation p (2,000 draws, seed 0), as gb_clinvar.py;
  unfloored scores (rank metrics);
* Lacoste L0_author expert labels on all available variants: recall, precision, AUROC [CI], AP [CI] (setting_table.py);
* HPA retrieval: mean display normalized mAP [gene-bootstrap CI] and significant locations (setting_table.py).
Writes standard.csv and standard.md in --table.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl


def gene_balanced(summary: pl.DataFrame, rep: str, ch: str, clip: bool, n_boot=2000, seed=0):
    d = summary.filter((pl.col('representation') == rep) & (pl.col('channel') == ch)).drop_nulls('mean_score')
    v = d['mean_score'].to_numpy()
    if clip:
        v = np.clip(v, 0, None)
    ug, inv = np.unique(d['gene'].to_numpy(), return_inverse=True)
    gmean = np.bincount(inv, weights=v) / np.bincount(inv)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=n_boot).astype(float)
    b = (w @ gmean) / w.sum(1)
    return float(gmean.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), int(len(v)), int(len(ug))


def within_gene(clin: pl.DataFrame, rep: str, ch: str, n_perm=2000, seed=0):
    d = clin.filter((pl.col('representation') == rep) & (pl.col('channel') == ch)).drop_nulls('mean_score')
    groups = []
    for _, s in d.group_by('gene', maintain_order=True):
        y, v = s['y'].to_numpy(), s['mean_score'].to_numpy()
        if y.min() != y.max():
            groups.append((y, v))
    groups.sort(key=lambda g: (len(g[0]), g[1].sum()))

    def stats(gs):
        per, c, t = [], 0.0, 0.0
        for y, v in gs:
            diff = v[y == 1][:, None] - v[y == 0][None, :]
            cc = (diff > 0).sum() + 0.5 * (diff == 0).sum()
            per.append(cc / diff.size)
            c += cc
            t += diff.size
        return c / t, float(np.mean(per))
    w, m = stats(groups)
    rng = np.random.default_rng(seed)
    null = np.array([stats([(rng.permutation(y), v) for y, v in groups]) for _ in range(n_perm)])
    return dict(weighted=w, p_weighted=(1 + (null[:, 0] >= w).sum()) / (n_perm + 1), gene_balanced=m,
                p_gene_balanced=(1 + (null[:, 1] >= m).sum()) / (n_perm + 1), genes=len(groups))


def pv(p):
    return '<0.001' if p < 0.001 else f'{p:.3f}'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reports', type=Path, required=True, help='run_setting_reports.py output (xgb/, pa/)')
    ap.add_argument('--table', type=Path, required=True, help='setting_table.py output (table.csv, hpa.csv)')
    ap.add_argument('--setting', nargs=3, action='append', required=True, metavar=('REP', 'CHANNEL', 'LABEL'))
    a = ap.parse_args()
    t1 = pd.read_csv(a.table / 'table.csv').set_index('setting')
    hpa = pd.read_csv(a.table / 'hpa.csv').set_index('setting') if (a.table / 'hpa.csv').exists() else None
    summ, clin = {}, {}
    for task in ('xgb', 'pa'):
        s = pl.read_parquet(a.reports / task / 'allele_summary.parquet').filter(pl.col('cohort') == 'any_available')
        summ[task] = s.with_columns(gene=pl.col('allele').str.split('_').list.first())
        c = pl.read_parquet(a.reports / task / 'clinical-alleles.parquet').filter(
            (pl.col('predictor') == 'clinvar') & (pl.col('cohort') == 'complete_pair_any') & pl.col('coarse_label').is_in(['Pathogenic', 'Benign']))
        clin[task] = c.with_columns(gene=pl.col('allele').str.split('_').list.first(),
                                    y=(pl.col('coarse_label') == 'Pathogenic').cast(pl.Int8))
    rows = []
    for rep, ch, label in a.setting:
        r = {'setting': label, 'representation': rep, 'channel': ch}
        t = t1.loc[label]
        for task in ('xgb', 'pa'):
            gm, lo, hi, n, g = gene_balanced(summ[task], rep, ch, clip=(task == 'pa'))
            wg = within_gene(clin[task], rep, ch)
            r.update({f'{task}_score_gb': gm, f'{task}_score_gb_lo': lo, f'{task}_score_gb_hi': hi, f'{task}_n': n, f'{task}_genes': g,
                      f'{task}_score_gb_table1_unfloored': t[f'{task}_score_gene_macro'],
                      f'{task}_hits': int(t[f'{task}_hits']), f'{task}_hit_rate_gb': t[f'{task}_hit_rate_gene_macro'],
                      f'{task}_hit_rate_gb_lo': t[f'{task}_hit_rate_gene_macro_lo'], f'{task}_hit_rate_gb_hi': t[f'{task}_hit_rate_gene_macro_hi'],
                      f'{task}_control_hit_rate': t[f'{task}_control_hit_rate'],
                      f'{task}_clinvar_within_weighted': wg['weighted'], f'{task}_clinvar_within_weighted_p': wg['p_weighted'],
                      f'{task}_clinvar_within_weighted_table1': t[f'{task}_clinvar_within_AUROC'],
                      f'{task}_clinvar_within_gene_balanced': wg['gene_balanced'], f'{task}_clinvar_within_gene_balanced_p': wg['p_gene_balanced'],
                      f'{task}_clinvar_within_genes': wg['genes'], f'{task}_clinvar_labelled': int(t[f'{task}_clinvar_labelled']),
                      **{f'{task}_L0_{k}': t[f'{task}_L0_{k}'] for k in ('TP', 'n_pos', 'FP', 'n_neg', 'recall', 'precision',
                                                                         'AUROC', 'AUROC_lo', 'AUROC_hi', 'AP', 'AP_lo', 'AP_hi')}})
        if hpa is not None and label in hpa.index:
            h = hpa.loc[label]
            r.update(hpa_mean=h.mean_display, hpa_lo=h.ci_lo, hpa_hi=h.ci_hi, hpa_significant=int(h.significant), hpa_locations=int(h.locations))
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(a.table / 'standard.csv', index=False)
    f = lambda v, lo, hi, d=3: f'{v:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]'  # noqa: E731
    x0 = out.iloc[0]
    lines = [f"Table 1 standard. Scores, hits and expert labels: all available variants (any_available; XGB n = {x0.xgb_n}, PA n = {x0.pa_n}); "
             'gene-balanced = mean over reference genes of the per-gene mean; PA mAP_norm floored at 0 per variant before averaging; '
             '95% CIs from 2,000 gene-bootstrap draws (seed 0). Control rate = Šidák hit rate of control pairs (pooled). '
             f'ClinVar within gene: complete pairs (labelled XGB {x0.xgb_clinvar_labelled}, PA {x0.pa_clinvar_labelled}), '
             'comparison-weighted / gene-balanced AUROC (unfloored score), within-gene permutation p. Expert = Lacoste L0_author labels '
             f'({int(x0.xgb_L0_n_pos)} positives, {int(x0.xgb_L0_n_neg)} labelled negatives). HPA: mean normalized mAP over display locations.', '',
             '| setting | XGB AUROC (gene-bal.) | PA mAP_norm≥0 (gene-bal.) | Šidák hits XGB / PA (gene-bal. rate) | control rate XGB / PA | '
             'ClinVar within gene XGB: weighted / gene-bal. (p) | same, PA | expert XGB: recall, precision, AUROC, AP | expert PA: recall, AUROC, AP | HPA mean [CI] (sig.) |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for r in out.itertuples():
        lines.append(
            f'| {r.setting} | {f(r.xgb_score_gb, r.xgb_score_gb_lo, r.xgb_score_gb_hi)} | {f(r.pa_score_gb, r.pa_score_gb_lo, r.pa_score_gb_hi)} | '
            f'{r.xgb_hits} ({100 * r.xgb_hit_rate_gb:.0f}%) / {r.pa_hits} ({100 * r.pa_hit_rate_gb:.0f}%) | '
            f'{100 * r.xgb_control_hit_rate:.1f}% / {100 * r.pa_control_hit_rate:.1f}% | '
            f'{r.xgb_clinvar_within_weighted:.3f} ({pv(r.xgb_clinvar_within_weighted_p)}) / {r.xgb_clinvar_within_gene_balanced:.3f} ({pv(r.xgb_clinvar_within_gene_balanced_p)}) | '
            f'{r.pa_clinvar_within_weighted:.3f} ({pv(r.pa_clinvar_within_weighted_p)}) / {r.pa_clinvar_within_gene_balanced:.3f} ({pv(r.pa_clinvar_within_gene_balanced_p)}) | '
            f'{int(r.xgb_L0_TP)}/{int(r.xgb_L0_n_pos)}, {r.xgb_L0_precision:.2f}, {r.xgb_L0_AUROC:.2f}, {r.xgb_L0_AP:.2f} | '
            f'{int(r.pa_L0_TP)}/{int(r.pa_L0_n_pos)}, {r.pa_L0_AUROC:.2f}, {r.pa_L0_AP:.2f} | '
            + (f'{f(r.hpa_mean, r.hpa_lo, r.hpa_hi)} ({r.hpa_significant}/{r.hpa_locations})' if not (isinstance(getattr(r, "hpa_mean", None), float) and math.isnan(r.hpa_mean)) else '–')
            + ' |')
    md = '\n'.join(lines) + '\n'
    (a.table / 'standard.md').write_text(md)
    print(md)
    chk = out[['setting', 'xgb_clinvar_within_weighted', 'xgb_clinvar_within_weighted_table1', 'pa_clinvar_within_weighted', 'pa_clinvar_within_weighted_table1']]
    print(chk.to_string())


if __name__ == '__main__':
    main()
