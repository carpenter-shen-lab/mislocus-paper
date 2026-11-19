#!/usr/bin/env python3
"""Issue #3 task 2: report frozen and MisLocus-adapted settings in separate tables.

Reads completed reports (22_report_clinical outputs: allele_summary.parquet,
hit-rate-table.csv, continuous-statistics.csv) for XGB and PA, and HPA scores
(display.csv per setting). Writes one table per group with ranks within the group and
the overall rank, so a reader can see both. No values are recomputed.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

GROUPS = {
    'MisLocus-adapted': [('subcell_finetuned_vit', 'EMBED'), ('subcell_finetuned_mae', 'EMBED'), ('cytoself', 'combined')],
    'frozen': [('subcell_portable_rbg_vit', 'EMBED'), ('subcell_portable_rbg_mae', 'EMBED'), ('vit', 'ALL'),
               ('vit', 'GFP'), ('cellprofiler', 'ALL'), ('cellprofiler', 'GFP')],
}
HPA_CHANNEL = {'EMBED': 'EMBED', 'combined': 'combined', 'ALL': 'ALL', 'GFP': 'GFP'}


def summarise(task_dir, task):
    summary = pd.read_parquet(task_dir / 'allele_summary.parquet')
    hits = pd.read_csv(task_dir / 'hit-rate-table.csv')
    stats = pd.read_csv(task_dir / 'continuous-statistics.csv')
    rows = {}
    for (rep, ch), group in summary.groupby(['representation', 'channel']):
        row = {}
        for cohort in ('any_available', 'complete_pair_any'):
            sub = group[group.cohort == cohort]
            row[f'{task}_median_{cohort}'] = sub.mean_score.median()
            row[f'{task}_n_{cohort}'] = len(sub)
        for cohort in ('any_available', 'complete_pair_any', 'complete_pair_all'):
            h = hits[(hits.representation == rep) & (hits.channel == ch) & (hits.cohort == cohort)]
            row[f'{task}_hit_rate_{cohort}'] = float(h.hit_fraction.iloc[0]) if len(h) else float('nan')
        s = stats[(stats.representation == rep) & (stats.channel == ch) & (stats.predictor == 'clinvar') & (stats.tier == 'coarse')]
        row[f'{task}_clinvar_rank_biserial'] = float(s.rank_biserial_P_minus_B.iloc[0]) if len(s) else float('nan')
        row[f'{task}_clinvar_MWU_q'] = float(s.MWU_q.iloc[0]) if len(s) else float('nan')
        rows[(rep, ch)] = row
    return rows


def hpa(hpa_root, rep, ch):
    path = Path(hpa_root) / rep / 'display.csv'
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    frame = frame[(frame.channel == HPA_CHANNEL.get(ch, ch)) & (frame.measured_gene_count >= 3)]
    return {'hpa_mean_norm_mAP': frame.mAP_hpa_norm.mean(), 'hpa_significant_locations': int(frame.below_corrected_p_hpa.sum()),
            'hpa_locations': len(frame)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xgb', type=Path, required=True, help='reports/xgb directory')
    parser.add_argument('--pa', type=Path, required=True, help='reports/pa directory')
    parser.add_argument('--hpa', type=Path, required=True, help='scores/hpa root (one directory per representation)')
    parser.add_argument('--label', required=True, help='e.g. "run 002, T4 v1" (recorded in the output)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    xgb, pa = summarise(args.xgb, 'xgb'), summarise(args.pa, 'pa')
    rows = []
    for group, settings in GROUPS.items():
        for rep, ch in settings:
            rows.append({'group': group, 'representation': rep, 'channel': ch, **xgb.get((rep, ch), {}),
                         **pa.get((rep, ch), {}), **hpa(args.hpa, rep, ch)})
    frame = pd.DataFrame(rows)
    metrics = ['xgb_median_complete_pair_any', 'xgb_hit_rate_complete_pair_any', 'pa_median_any_available',
               'pa_hit_rate_any_available', 'xgb_clinvar_rank_biserial', 'pa_clinvar_rank_biserial', 'hpa_mean_norm_mAP']
    for metric in metrics:
        if metric in frame:
            frame[f'rank_overall_{metric}'] = frame[metric].rank(ascending=False, method='min').astype('Int64')
            frame[f'rank_in_group_{metric}'] = frame.groupby('group')[metric].rank(ascending=False, method='min').astype('Int64')
    args.output.mkdir(parents=True, exist_ok=True)
    for group, sub in frame.groupby('group'):
        name = 'adapted' if group.startswith('MisLocus') else 'frozen'
        sub.to_csv(args.output / f'{name}.csv', index=False)
    frame.to_csv(args.output / 'all.csv', index=False)
    (args.output / 'source.json').write_text(json.dumps({'label': args.label, 'xgb': str(args.xgb), 'pa': str(args.pa),
                                                        'hpa': str(args.hpa)}, indent=2) + '\n')
    print(frame[['group', 'representation', 'channel'] + [m for m in metrics if m in frame]].to_string(index=False))


if __name__ == '__main__':
    main()
