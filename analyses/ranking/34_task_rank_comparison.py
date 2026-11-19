#!/usr/bin/env python3
"""Rank representations on localization retrieval (HPA) vs mislocalization detection (issue #10, reviewer sdcK).

Inputs (all read-only):
* HPA: ``--hpa-root`` directories laid out as ``<root>/<representation>/{<channel>-query-ap.parquet,display.csv}``
  (``scores/hpa`` of a scoring run). Several roots may be given; the first root that has a setting wins.
* Detection: ``--report xgb DIR`` and ``--report pa DIR`` (completed hit-cohort reports with ``allele_summary.parquet``).
  Score metrics use the ``--score-cohort`` (default ``complete_pair_any``) mean scores; the any-rule hit rate uses the
  ``--score-cohort`` hits and the strict hit rate the ``complete_pair_all`` hits.
* ``--any-calls TASK PATH`` (optional): replaces the any-rule hits with a ``calls.parquet`` condition (``--any-condition``,
  default ``sidak``), e.g. the v1 Šidák calls from issue #6. Under protocol v2 the report hits are already Šidák.

Method: one paired gene bootstrap (``--boot`` replicates). Each replicate draws gene multiplicities with replacement from
the union of the HPA query genes and the detection genes, and the same draw weights both tasks. Spearman and Kendall
between the HPA score and each detection metric over settings, percentile CIs, per-setting rank CIs, and pairwise
order-flip probabilities. Score metrics are primary; hit rates depend on the per-setting control threshold.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from prot_loc_benchmark.benchmark import rank_comparison as rc
from prot_loc_benchmark.benchmark.gene_balanced import gene_bootstrap_counts, gene_from_allele

LABELS = {
    ('subcell_finetuned_vit', 'EMBED'): 'SubCell ViT fine-tuned 4ch',
    ('subcell_finetuned_mae', 'EMBED'): 'SubCell MAE fine-tuned 4ch',
    ('subcell_portable_rbg_vit', 'EMBED'): 'SubCell ViT frozen 3ch (released)',
    ('subcell_portable_rbg_mae', 'EMBED'): 'SubCell MAE frozen 3ch (released)',
    ('subcell_frozen_bg_vit', 'EMBED'): 'SubCell ViT frozen 2ch',
    ('subcell_frozen_bg_mae', 'EMBED'): 'SubCell MAE frozen 2ch',
    ('subcell_frozen_rbg_vit', 'EMBED'): 'SubCell ViT frozen 3ch (new)',
    ('subcell_frozen_rbg_mae', 'EMBED'): 'SubCell MAE frozen 3ch (new)',
    ('subcell_frozen_rybg_vit', 'EMBED'): 'SubCell ViT frozen 4ch',
    ('subcell_frozen_rybg_mae', 'EMBED'): 'SubCell MAE frozen 4ch',
    ('vit', 'ALL'): 'MorphEm ALL', ('vit', 'GFP'): 'MorphEm GFP',
    ('cellprofiler', 'ALL'): 'CellProfiler ALL', ('cellprofiler', 'GFP'): 'CellProfiler GFP',
    ('cytoself', 'combined'): 'cytoself',
}
SHORT = {
    'SubCell ViT fine-tuned 4ch': 'SC-ViT ft', 'SubCell MAE fine-tuned 4ch': 'SC-MAE ft',
    'SubCell ViT frozen 3ch (released)': 'SC-ViT 3ch', 'SubCell MAE frozen 3ch (released)': 'SC-MAE 3ch',
    'SubCell ViT frozen 2ch': 'SC-ViT 2ch', 'SubCell MAE frozen 2ch': 'SC-MAE 2ch',
    'SubCell ViT frozen 3ch (new)': 'SC-ViT 3ch*', 'SubCell MAE frozen 3ch (new)': 'SC-MAE 3ch*',
    'SubCell ViT frozen 4ch': 'SC-ViT 4ch', 'SubCell MAE frozen 4ch': 'SC-MAE 4ch',
    'MorphEm ALL': 'MorphEm ALL', 'MorphEm GFP': 'MorphEm GFP', 'CellProfiler ALL': 'CP ALL',
    'CellProfiler GFP': 'CP GFP', 'cytoself': 'cytoself',
}
FAMILY_COLOR = {'SubCell': '#2a78d6', 'MorphEm': '#eb6834', 'CellProfiler': '#1baf7a', 'cytoself': '#e87ba4'}


def sha256(path: Path) -> str:
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def git_commit() -> str:
    try:
        return subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parent, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def find_hpa(roots: list[Path], rep: str, channel: str) -> tuple[Path, Path]:
    for root in roots:
        q, d = root / rep / f'{channel}-query-ap.parquet', root / rep / 'display.csv'
        if q.exists() and d.exists():
            return q, d
    raise FileNotFoundError(f'No HPA query-AP for {rep}/{channel} under {roots}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--hpa-root', type=Path, action='append', required=True)
    p.add_argument('--report', nargs=2, action='append', metavar=('TASK', 'DIR'), required=True)
    p.add_argument('--any-calls', nargs=2, action='append', default=[], metavar=('TASK', 'CALLS'))
    p.add_argument('--any-condition', default='sidak')
    p.add_argument('--any-rule-label', required=True, help='name of the any-batch rule of the hit calls, e.g. sidak')
    p.add_argument('--protocol', required=True, help='protocol label written on every number, e.g. v1 or v2')
    p.add_argument('--settings', nargs='+', default=None, metavar='REP:CHANNEL')
    p.add_argument('--score-cohort', default='complete_pair_any')
    p.add_argument('--strict-cohort', default='complete_pair_all')
    p.add_argument('--shared-genes-only', action='store_true', help='sensitivity: restrict both tasks to shared genes')
    p.add_argument('--gene-macro-check', type=Path, default=None,
                   help='issue #8 tables dir (<task>/score-summary.csv) to cross-check gene-macro point estimates')
    p.add_argument('--boot', type=int, default=2000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--output', type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    reports = {task: Path(d) for task, d in args.report}
    if set(reports) != {'xgb', 'pa'}:
        raise SystemExit('Give --report xgb DIR and --report pa DIR')
    any_calls = {task: Path(path) for task, path in args.any_calls}
    inputs = {}

    summaries = {}
    for task, d in reports.items():
        path = d / 'allele_summary.parquet'
        inputs[f'{task}_allele_summary'] = path
        summaries[task] = pd.read_parquet(path)
    if args.settings:
        settings = [tuple(s.split(':', 1)) for s in args.settings]
    else:
        keys = [set(map(tuple, s[['representation', 'channel']].drop_duplicates().to_numpy())) for s in summaries.values()]
        settings = sorted(keys[0] & keys[1], key=lambda k: list(LABELS).index(k) if k in LABELS else 999)
    labels = [LABELS.get(s, f'{s[0]} {s[1]}') for s in settings]

    # Detection: allele x setting matrices per task and cohort.
    def matrix(frame: pd.DataFrame, cohort: str, column: str) -> pd.DataFrame:
        sub = frame[frame['cohort'] == cohort]
        wide = sub.pivot(index='allele', columns=['representation', 'channel'], values=column)
        wide = wide.reindex(columns=pd.MultiIndex.from_tuples(settings))
        if wide.isna().any().any():
            raise ValueError(f'Cohort {cohort} does not cover every setting on the same alleles')
        return wide

    det = {}
    for task, frame in summaries.items():
        scores = matrix(frame, args.score_cohort, 'mean_score')
        hits_any = matrix(frame, args.score_cohort, 'hit').astype(float)
        if task in any_calls:
            inputs[f'{task}_any_calls'] = any_calls[task]
            calls = pd.read_parquet(any_calls[task])
            calls = calls[calls['condition'] == args.any_condition]
            hits_any = matrix(calls, args.score_cohort, 'hit').astype(float).reindex(scores.index)
            if hits_any.isna().any().any():
                raise ValueError(f'{task} any-rule calls do not cover the score cohort')
        hits_strict = matrix(frame, args.strict_cohort, 'hit').astype(float)
        det[task] = {'scores': scores, 'hits_any': hits_any, 'hits_strict': hits_strict}

    # HPA queries per setting.
    hpa_roots = args.hpa_root
    hpa = []
    for rep, channel in settings:
        qpath, dpath = find_hpa(hpa_roots, rep, channel)
        inputs[f'hpa_{rep}_{channel}_query_ap'] = qpath
        inputs[f'hpa_{rep}_{channel}_display'] = dpath
        query = pd.read_parquet(qpath)
        display = pd.read_csv(dpath)
        display = display[display['channel'] == channel]
        hpa.append((query, sorted(display['hpa_location']), display))
    locations = hpa[0][1]
    query_keys = hpa[0][0][['Metadata_symbol', 'Metadata_hpa_locations']].apply(tuple, axis=1).tolist()
    for query, locs, _ in hpa:
        if locs != locations or query[['Metadata_symbol', 'Metadata_hpa_locations']].apply(tuple, axis=1).tolist() != query_keys:
            raise ValueError('HPA query sets or displayed locations differ between settings')

    # Gene universe and optional shared-gene restriction.
    hpa_genes = np.asarray(hpa[0][0]['Metadata_symbol'], dtype=object)
    det_genes = {t: {c: gene_from_allele(det[t][c].index) for c in det[t]} for t in det}
    all_det = set(itertools.chain.from_iterable(set(g) for t in det_genes.values() for g in t.values()))
    shared = set(hpa_genes) & all_det
    if args.shared_genes_only:
        keep_q = np.isin(hpa_genes, list(shared))
        hpa = [(q[keep_q].reset_index(drop=True), locs, disp) for q, locs, disp in hpa]
        hpa_genes = hpa_genes[keep_q]
        for t in det:
            for c in det[t]:
                keep = np.isin(det_genes[t][c], list(shared))
                det[t][c] = det[t][c][keep]
                det_genes[t][c] = det_genes[t][c][keep]
    universe = np.array(sorted(set(hpa_genes) | set(itertools.chain.from_iterable(
        set(g) for t in det_genes.values() for g in t.values()))), dtype=object)
    index = {g: i for i, g in enumerate(universe)}
    rng = np.random.default_rng(args.seed)
    weights = np.vstack([np.ones((1, len(universe)), int), gene_bootstrap_counts(len(universe), args.boot, rng)])

    def gidx(genes):
        return np.array([index[g] for g in genes])

    # Metric matrices: (1 + B, S); row 0 is the point estimate.
    metrics: dict[str, np.ndarray] = {}
    q_loc = np.array([locations.index(l) if l in locations else -1 for l in hpa[0][0]['Metadata_hpa_locations']])
    q_w = weights[:, gidx(hpa_genes)]
    metrics['hpa'] = np.column_stack([rc.hpa_location_score(q['normalized_average_precision'].to_numpy(), q_loc,
                                                            len(locations), q_w) for q, _, _ in hpa])
    metrics['hpa_unfloored'] = np.column_stack([rc.hpa_location_score(q['normalized_average_precision'].to_numpy(), q_loc,
                                                                      len(locations), q_w, floor=False) for q, _, _ in hpa])
    for task, name in [('xgb', 'auroc'), ('pa', 'map')]:
        s = det[task]['scores']
        g = gidx(det_genes[task]['scores'])
        w = weights[:, g]
        metrics[f'{task}_median_{name}'] = np.column_stack([rc.weighted_median(s.iloc[:, k].to_numpy(), w) for k in range(len(settings))])
        metrics[f'{task}_gene_macro_{name}'] = np.column_stack([rc.gene_macro_mean(s.iloc[:, k].to_numpy(), g, weights)
                                                               for k in range(len(settings))])
        h = det[task]['hits_any']
        metrics[f'{task}_hit_{args.any_rule_label}'] = np.column_stack(
            [rc.weighted_mean(h.iloc[:, k].to_numpy(), weights[:, gidx(det_genes[task]['hits_any'])]) for k in range(len(settings))])
        h = det[task]['hits_strict']
        metrics[f'{task}_hit_strict'] = np.column_stack(
            [rc.weighted_mean(h.iloc[:, k].to_numpy(), weights[:, gidx(det_genes[task]['hits_strict'])]) for k in range(len(settings))])

    metric_kind = {m: ('localization' if m.startswith('hpa') else 'hit rate' if '_hit_' in m else 'score') for m in metrics}
    detection = [m for m in metrics if not m.startswith('hpa')]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    # Per-setting table.
    rows = []
    for m, arr in metrics.items():
        point, boot = arr[0], arr[1:]
        lo, hi = rc.interval(boot)
        ranks = rc.descending_ranks(arr)
        rlo, rhi = rc.interval(ranks[1:])
        for k, label in enumerate(labels):
            rows.append({'protocol': args.protocol, 'metric': m, 'kind': metric_kind[m], 'setting': label,
                         'representation': settings[k][0], 'channel': settings[k][1], 'estimate': point[k],
                         'lo': lo[k], 'hi': hi[k], 'rank': ranks[0, k], 'rank_lo': rlo[k], 'rank_hi': rhi[k]})
    per_setting = pd.DataFrame(rows)
    per_setting.to_csv(out / 'settings.csv', index=False)

    # Correlations: every pair of metrics (HPA rows are the question; detection-detection rows give context).
    n = len(settings)
    if n <= 9:  # exact null over all n! orderings
        perm_rank = np.array(list(itertools.permutations(range(1, n + 1))))
    else:  # Monte Carlo null
        perm_rank = np.argsort(np.random.default_rng(args.seed + 1).random((200_000, n)), axis=1) + 1
    corr_rows = []
    for a, b in itertools.combinations(metrics, 2):
        point = rc.rank_correlations(metrics[a][0], metrics[b][0])
        boot = rc.bootstrap_rank_correlations(metrics[a][1:], metrics[b][1:])
        rlo, rhi = rc.interval(boot['spearman'])
        tlo, thi = rc.interval(boot['kendall'])
        ra, rb = rc.descending_ranks(metrics[a][0]), rc.descending_ranks(metrics[b][0])
        rb_c = rb - rb.mean()
        ra_perm = ra[perm_rank - 1] - ra.mean()
        num = ra_perm @ rb_c
        denom = np.sqrt((ra_perm ** 2).sum(1) * (rb_c ** 2).sum())
        observed = ((ra - ra.mean()) @ rb_c) / np.sqrt(((ra - ra.mean()) ** 2).sum() * (rb_c ** 2).sum())
        perm_p = float(np.mean(np.abs(num / denom) >= abs(observed) - 1e-12))
        disc = rc.pairwise_order(metrics[a][0], metrics[b][0], metrics[a][1:], metrics[b][1:], labels)
        robust = sum(r['discordant'] and r['p_a_flip'] <= .05 and r['p_b_flip'] <= .05 for r in disc)
        corr_rows.append({'protocol': args.protocol, 'metric_a': a, 'metric_b': b, 'kind_b': metric_kind[b],
                          'spearman': point['spearman'], 'spearman_lo': rlo, 'spearman_hi': rhi,
                          'spearman_perm_p': perm_p, 'kendall': point['kendall'], 'kendall_lo': tlo,
                          'kendall_hi': thi, 'kendall_p': point['kendall_p'],
                          'p_boot_spearman_le_0': float(np.nanmean(boot['spearman'] <= 0)),
                          'n_pairs': len(disc), 'n_discordant_pairs': sum(r['discordant'] for r in disc),
                          'n_robust_discordant_pairs': robust,
                          'mean_p_tasks_disagree': float(np.mean([r['p_tasks_disagree'] for r in disc]))})
        if a == 'hpa' and b in detection:
            pd.DataFrame(disc).assign(protocol=args.protocol, metric_a=a, metric_b=b).to_csv(out / f'pairs-hpa-vs-{b}.csv', index=False)
    corr = pd.DataFrame(corr_rows)
    corr.to_csv(out / 'correlations.csv', index=False)

    # Gene-macro cross-check against issue #8 tables.
    check = {}
    if args.gene_macro_check is not None:
        for task, name, metric in [('xgb', 'auroc', 'xgb_AUROC_mean'), ('pa', 'map', 'pa_mAP_norm_mean')]:
            path = args.gene_macro_check / task / 'score-summary.csv'
            if not path.exists():
                continue
            table = pd.read_csv(path)
            table = table[table['metric'] == metric] if 'metric' in table else table
            ref = {(r.representation, r.channel): r.gene_macro for r in table.itertuples()}
            ours = metrics[f'{task}_gene_macro_{name}'][0]
            diffs = [abs(ours[k] - ref[s]) for k, s in enumerate(settings) if s in ref]
            check[task] = {'table': str(path), 'n_compared': len(diffs), 'max_abs_diff': float(max(diffs)) if diffs else None}

    summary = {
        'issue': 'the analysis repository#10', 'protocol': args.protocol, 'any_rule': args.any_rule_label,
        'any_condition_from_calls': args.any_condition if any_calls else None, 'code_commit': git_commit(),
        'score_cohort': args.score_cohort, 'strict_cohort': args.strict_cohort, 'boot': args.boot, 'seed': args.seed,
        'shared_genes_only': args.shared_genes_only, 'settings': labels,
        'genes': {'universe': len(universe), 'hpa_query_genes': len(set(hpa_genes)), 'shared': len(shared),
                  **{f'{t}_{c}': int(len(set(det_genes[t][c]))) for t in det for c in det[t]}},
        'alleles': {f'{t}_{c}': int(len(det[t][c])) for t in det for c in det[t]},
        'hpa_queries': int(len(hpa_genes)), 'hpa_locations': len(locations),
        'bootstrap': 'paired gene bootstrap: multinomial gene multiplicities over the union of HPA query genes and '
                     'detection genes, shared by both tasks within a replicate; HPA retrieval database fixed',
        'gene_macro_check': check,
        'inputs': {k: {'path': str(v), 'sha256': sha256(v)} for k, v in inputs.items()},
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2))
    write_markdown(out, args, labels, per_setting, corr, detection)
    plot(out, args, labels, metrics, detection)
    print(json.dumps({'output': str(out), 'gene_macro_check': check}, indent=2))


def write_markdown(out, args, labels, per_setting, corr, detection):
    lines = [f'# HPA vs detection rankings (protocol {args.protocol}; any-rule hits: {args.any_rule_label})', '',
             f'Paired gene bootstrap, B={args.boot}, seed {args.seed}. Score cohort `{args.score_cohort}`; strict hits '
             f'`{args.strict_cohort}`. {"Shared genes only. " if args.shared_genes_only else ""}'
             'Rank 1 = best. CIs are 2.5–97.5% bootstrap percentiles.', '',
             '## Correlation with the HPA ranking', '',
             '| detection metric | kind | Spearman ρ [95% CI] | perm p | Kendall τ [95% CI] | discordant pairs (robust) | mean P(tasks disagree) |',
             '|---|---|---|---|---|---|---|']
    for r in corr[(corr.metric_a == 'hpa') & corr.metric_b.isin(detection)].itertuples():
        lines.append(f'| {r.metric_b} | {r.kind_b} | {r.spearman:.2f} [{r.spearman_lo:.2f}, {r.spearman_hi:.2f}] | '
                     f'{r.spearman_perm_p:.3f} | {r.kendall:.2f} [{r.kendall_lo:.2f}, {r.kendall_hi:.2f}] | '
                     f'{r.n_discordant_pairs}/{r.n_pairs} ({r.n_robust_discordant_pairs}) | {r.mean_p_tasks_disagree:.2f} |')
    lines += ['', '"Robust" discordant pairs: the two tasks order the pair oppositely and each order flips in ≤5% of '
              'replicates.', '', '## Per-setting estimates and ranks', '']
    metrics = list(dict.fromkeys(per_setting.metric))
    lines.append('| setting | ' + ' | '.join(metrics) + ' |')
    lines.append('|---|' + '---|' * len(metrics))
    for label in labels:
        cells = []
        for m in metrics:
            r = per_setting[(per_setting.metric == m) & (per_setting.setting == label)].iloc[0]
            cells.append(f'{r.estimate:.3f} ({r["rank"]:g}; {round(r.rank_lo, 1):g}–{round(r.rank_hi, 1):g})')
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Cells: estimate (rank; 95% rank interval).', '',
              f'## Leaderboard (protocol {args.protocol}; estimate [95% gene-bootstrap CI]; ordered by XGB median AUROC)', '']
    board = [m for m in metrics if m != 'hpa_unfloored']
    lines.append('| setting | ' + ' | '.join(board) + ' |')
    lines.append('|---|' + '---|' * len(board))
    order = per_setting[per_setting.metric == 'xgb_median_auroc'].sort_values('estimate', ascending=False).setting
    for label in order:
        cells = []
        for m in board:
            r = per_setting[(per_setting.metric == m) & (per_setting.setting == label)].iloc[0]
            cells.append(f'{r.estimate:.3f} [{r.lo:.3f}, {r.hi:.3f}]')
        lines.append(f'| {label} | ' + ' | '.join(cells) + ' |')
    lines += ['', '## Correlations among detection metrics (context)', '',
              '| a | b | Spearman ρ [95% CI] | Kendall τ |', '|---|---|---|---|']
    for r in corr[~corr.metric_a.str.startswith('hpa') & ~corr.metric_b.str.startswith('hpa')].itertuples():
        lines.append(f'| {r.metric_a} | {r.metric_b} | {r.spearman:.2f} [{r.spearman_lo:.2f}, {r.spearman_hi:.2f}] | {r.kendall:.2f} |')
    (out / 'results.md').write_text('\n'.join(lines) + '\n')


def plot(out, args, labels, metrics, detection):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    panels = [m for m in detection if '_gene_macro_' not in m]
    ncol = 3
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.2 * nrow), squeeze=False)
    n = len(labels)
    hr = rc.descending_ranks(metrics['hpa'])
    hlo, hhi = rc.interval(hr[1:])
    colors = [next(c for f, c in FAMILY_COLOR.items() if label.startswith(f) or f in label) for label in labels]
    for ax, m in zip(axes.flat, panels):
        dr = rc.descending_ranks(metrics[m])
        dlo, dhi = rc.interval(dr[1:])
        ax.plot([1, n], [1, n], color='#b5b4ad', lw=1, zorder=0)
        for k in range(n):
            ax.errorbar(hr[0, k], dr[0, k], xerr=[[hr[0, k] - hlo[k]], [hhi[k] - hr[0, k]]],
                        yerr=[[dr[0, k] - dlo[k]], [dhi[k] - dr[0, k]]], fmt='o', ms=7, color=colors[k],
                        ecolor=colors[k], elinewidth=1, alpha=.85, mec='white', mew=1.5)
            ax.annotate(SHORT.get(labels[k], labels[k]), (hr[0, k], dr[0, k]), xytext=(5, 4), textcoords='offset points',
                        fontsize=7, color='#3d3d3a')
        rho = rc.rank_correlations(metrics['hpa'][0], metrics[m][0])['spearman']
        ax.set_title(f'{m}  (ρ = {rho:.2f})', fontsize=9)
        ax.set_xlim(n + .7, .3)
        ax.set_ylim(n + .7, .3)
        ax.set_xlabel('HPA retrieval rank', fontsize=8)
        ax.set_ylabel('detection rank', fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(color='#e8e7e1', lw=.6)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis('off')
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=f) for f, c in FAMILY_COLOR.items()
               if any(cc == c for cc in colors)]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False, fontsize=8)
    fig.suptitle(f'Rank–rank: HPA retrieval vs mislocalization detection (protocol {args.protocol}; '
                 f'bars = 95% paired gene-bootstrap rank intervals)', fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .96))
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'rank-rank.{ext}', dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    main()
