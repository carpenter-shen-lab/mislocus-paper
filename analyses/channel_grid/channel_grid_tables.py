#!/usr/bin/env python3
"""Issue #33: gene-balanced tables for the fine-tuned SubCell ViT channel grid (protocol T4 v2).

Reporting standard (paper Table 1, #28): headline = all available variants (``any_available`` cohort),
gene-balanced score (macro over reference genes: mean over genes of the per-gene mean allele score) with a
2,000-draw gene-bootstrap 95% CI (seed 0). Held-out vs seen genes use the same metric within each gene subset.

Input: a ``heldout_comparison.py`` output directory (``{task}-any_available-wide.parquet``, ``report.json``):
one hit_cohorts call per task over all settings, so every setting shares the allele/batch support.

Per task (XGB mean T4 AUROC, PA normalized mAP) and gene subset (held_out, seen, all):
* per setting: n alleles / genes, gene-macro score [CI], gene-macro Šidák hit rate [CI];
* per comparison a:b (e.g. fine-tuned:frozen): gene-macro difference [CI] on alleles scored by both
  (gene bootstrap: genes resampled once, both settings evaluated on the same draw);
* difference in differences (held_out minus seen) of that gain, bootstrap stratified by gene subset.
--clip-pa floors each variant's PA mAP_norm at 0 before averaging (the paper's Table 1 standard since #28,
2026-11-15; hits are unchanged). Supplementary paired statistics (median, Wilcoxon, McNemar, median-based DiD)
are copied from report.json (complete pairs, unfloored). Writes gene-balanced.json and gene-balanced.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

N_BOOT, SEED = 2000, 0
METRIC = {'xgb': 'mean T4 AUROC', 'pa': 'normalized mAP'}


def gene_matrix(frame: pl.DataFrame, cols: list[str]):
    """Per-gene means of each column (alleles with all cols non-null), genes sorted."""
    t = frame.drop_nulls(cols).group_by('gene').agg([pl.col(c).cast(pl.Float64).mean() for c in cols]).sort('gene')
    return t['gene'].to_list(), t.select(cols).to_numpy()


def boot(m: np.ndarray, fn, rng) -> list[float]:
    n = len(m)
    draws = [fn(m[rng.integers(0, n, n)]) for _ in range(N_BOOT)]
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--comparison', type=Path, required=True, help='heldout_comparison.py output directory')
    ap.add_argument('--label', nargs=2, action='append', default=[], metavar=('SETTING', 'DISPLAY'))
    ap.add_argument('--gain', nargs='+', default=[], metavar='A:B', help='gene-macro differences a - b')
    ap.add_argument('--clip-pa', action='store_true', help='floor per-variant PA mAP_norm at 0 for score summaries')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    report = json.loads((a.comparison / 'report.json').read_text())
    held = set(report['held_out_genes'])
    names = dict(a.label)
    out = {'cohort': 'any_available', 'weighting': 'gene_macro', 'n_boot': N_BOOT, 'seed': SEED, 'pa_floored_at_0': a.clip_pa, 'tasks': {}}
    for task in ('xgb', 'pa'):
        path = a.comparison / f'{task}-any_available-wide.parquet'
        if not path.exists():
            continue
        wide = pl.read_parquet(path)
        settings = [c[len('score_'):] for c in wide.columns if c.startswith('score_')]
        if task == 'pa' and a.clip_pa:
            wide = wide.with_columns([pl.col(f'score_{s}').clip(lower_bound=0) for s in settings])
        subsets = {'held_out': wide.filter(pl.col('gene').is_in(list(held))),
                   'seen': wide.filter(~pl.col('gene').is_in(list(held))), 'all': wide}
        block = {}
        for name, frame in subsets.items():
            rng = np.random.default_rng(SEED)
            sub = {'per_setting': {}, 'gains': {}}
            for s in settings:
                genes, m = gene_matrix(frame, [f'score_{s}', f'hit_{s}'])
                sub['per_setting'][s] = {
                    'n_alleles': int(frame[f'score_{s}'].is_not_null().sum()), 'n_genes': len(genes),
                    'score': float(m[:, 0].mean()), 'score_ci': boot(m[:, 0], np.mean, rng),
                    'hit_rate': float(m[:, 1].mean()), 'hit_rate_ci': boot(m[:, 1], np.mean, rng)}
            for comp in a.gain:
                x, y = comp.split(':')
                if f'score_{x}' not in frame.columns or f'score_{y}' not in frame.columns:
                    continue
                genes, m = gene_matrix(frame, [f'score_{x}', f'score_{y}', f'hit_{x}', f'hit_{y}'])
                sub['gains'][comp] = {
                    'n_genes': len(genes), 'n_alleles': frame.drop_nulls([f'score_{x}', f'score_{y}']).height,
                    'score_difference': float((m[:, 0] - m[:, 1]).mean()),
                    'score_difference_ci': boot(m[:, 0] - m[:, 1], np.mean, rng),
                    'hit_rate_difference': float((m[:, 2] - m[:, 3]).mean()),
                    'hit_rate_difference_ci': boot(m[:, 2] - m[:, 3], np.mean, rng)}
            block[name] = sub
        rng = np.random.default_rng(SEED + 2)
        did = {}
        for comp in a.gain:
            x, y = comp.split(':')
            if f'score_{x}' not in wide.columns or f'score_{y}' not in wide.columns:
                continue
            _, mh = gene_matrix(subsets['held_out'], [f'score_{x}', f'score_{y}'])
            _, ms = gene_matrix(subsets['seen'], [f'score_{x}', f'score_{y}'])
            dh, ds = mh[:, 0] - mh[:, 1], ms[:, 0] - ms[:, 1]
            draws = [dh[rng.integers(0, len(dh), len(dh))].mean() - ds[rng.integers(0, len(ds), len(ds))].mean() for _ in range(N_BOOT)]
            did[comp] = {'score_difference': float(dh.mean() - ds.mean()),
                         'score_difference_ci': [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
        block['difference_in_differences'] = did
        cp = report['tasks'][task]['complete_pair_any']
        block['supplementary_complete_pairs'] = {
            subset: {comp: {k: cp[subset]['comparisons'][comp][k] for k in
                            ('n_alleles', 'median_difference', 'median_difference_ci', 'mean_delta', 'mean_delta_ci',
                             'wilcoxon_gene_mean_delta_p', 'hit_rate_difference', 'mcnemar_only_a', 'mcnemar_only_b', 'mcnemar_exact_p')}
                     for comp in a.gain if comp in cp.get(subset, {}).get('comparisons', {})}
            for subset in ('held_out', 'seen', 'all') if subset in cp}
        block['supplementary_complete_pairs']['difference_in_differences'] = {
            comp: cp['difference_in_differences'][comp] for comp in a.gain if comp in cp['difference_in_differences']}
        out['tasks'][task] = block
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / 'gene-balanced.json').write_text(json.dumps(out, indent=1) + '\n')
    (a.output / 'gene-balanced.md').write_text(markdown(out, names))
    print(markdown(out, names))


def fmt(v, ci=None, d=3, sign=False):
    s = f'{v:+.{d}f}' if sign else f'{v:.{d}f}'
    return s + (f' [{ci[0]:+.{d}f}, {ci[1]:+.{d}f}]' if sign else f' [{ci[0]:.{d}f}, {ci[1]:.{d}f}]') if ci else s


def markdown(out: dict, names: dict) -> str:
    lab = lambda s: names.get(s, s)  # noqa: E731
    lines = []
    if out.get('pa_floored_at_0'):
        METRIC['pa'] = 'mAP_norm (floored at 0 per variant)'
    for task, block in out['tasks'].items():
        n = {k: block[k]['per_setting'][next(iter(block[k]['per_setting']))] for k in ('held_out', 'seen', 'all')}
        lines += [f'#### {task.upper()}: gene-balanced {METRIC[task]} and Šidák hit rate, all available variants '
                  f'(any_available; held out {n["held_out"]["n_alleles"]} alleles / {n["held_out"]["n_genes"]} genes, '
                  f'seen {n["seen"]["n_alleles"]} / {n["seen"]["n_genes"]}, all {n["all"]["n_alleles"]} / {n["all"]["n_genes"]}); '
                  'macro over genes, 2,000-draw gene-bootstrap 95% CI', '',
                  f'| setting | held-out genes: {METRIC[task]} | seen genes: {METRIC[task]} | all genes: {METRIC[task]} | '
                  'hit rate held out | hit rate seen | hit rate all |', '|---|---|---|---|---|---|---|']
        for s in block['all']['per_setting']:
            p = {k: block[k]['per_setting'][s] for k in ('held_out', 'seen', 'all')}
            lines.append(f'| {lab(s)} | ' + ' | '.join(fmt(p[k]['score'], p[k]['score_ci']) for k in ('held_out', 'seen', 'all')) + ' | '
                         + ' | '.join(f"{100 * p[k]['hit_rate']:.0f}% [{100 * p[k]['hit_rate_ci'][0]:.0f}–{100 * p[k]['hit_rate_ci'][1]:.0f}]"
                                      for k in ('held_out', 'seen', 'all')) + ' |')
        if block['difference_in_differences']:
            lines += ['', f'Gene-balanced differences a − b ({task.upper()} {METRIC[task]}, all available variants scored by both; '
                      'difference in differences = held out − seen, bootstrap stratified by gene subset):', '',
                      '| a − b | held-out genes | seen genes | all genes | DiD (held out − seen) | Δ hit rate held out | Δ hit rate seen |',
                      '|---|---|---|---|---|---|---|']
            for comp, d in block['difference_in_differences'].items():
                g = {k: block[k]['gains'][comp] for k in ('held_out', 'seen', 'all')}
                x, y = comp.split(':')
                lines.append(f'| {lab(x)} − {lab(y)} | ' + ' | '.join(fmt(g[k]['score_difference'], g[k]['score_difference_ci'], sign=True)
                                                                    for k in ('held_out', 'seen', 'all'))
                             + f" | {fmt(d['score_difference'], d['score_difference_ci'], sign=True)} | "
                             + ' | '.join(fmt(g[k]['hit_rate_difference'], g[k]['hit_rate_difference_ci'], d=2, sign=True) for k in ('held_out', 'seen'))
                             + ' |')
            sup = block['supplementary_complete_pairs']
            lines += ['', f'Supplementary, complete pairs ({task.upper()}; paired per allele): median difference [CI], '
                      'Wilcoxon p on gene-mean deltas, McNemar a-only/b-only (p), median DiD [CI]:', '',
                      '| a − b | held out: Δ median | Wilcoxon p | McNemar | seen: Δ median | Wilcoxon p | McNemar | DiD Δ median |',
                      '|---|---|---|---|---|---|---|---|']
            for comp in block['difference_in_differences']:
                if comp not in sup.get('held_out', {}):
                    continue
                x, y = comp.split(':')
                cells = []
                for k in ('held_out', 'seen'):
                    c = sup[k][comp]
                    cells += [fmt(c['median_difference'], c['median_difference_ci'], sign=True), f"{c['wilcoxon_gene_mean_delta_p']:.3g}",
                              f"{c['mcnemar_only_a']}/{c['mcnemar_only_b']} ({c['mcnemar_exact_p']:.2g})"]
                dd = sup['difference_in_differences'].get(comp, {})
                cells.append(fmt(dd['median_difference'], dd['median_difference_ci'], sign=True) if dd else '–')
                lines.append(f'| {lab(x)} − {lab(y)} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
