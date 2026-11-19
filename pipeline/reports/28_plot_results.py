#!/usr/bin/env python3
"""Plot completed public workflow outputs and export the exact plotted data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--clinical-report', type=Path)
    choice.add_argument('--evaluation', type=Path)
    choice.add_argument('--gene-balanced-tables', type=Path,
                        help='One task directory of 25_export_tables.py --gene-balanced output; gene macro bars with pooled markers')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from prot_loc_benchmark.viz.results import bar_panel, significance_mark
    from prot_loc_benchmark.workflows.features import sha256, save_json
    directory = args.clinical_report or args.evaluation or args.gene_balanced_tables
    if args.gene_balanced_tables:
        receipt_path, prefix = directory.parent / 'export.json', directory.name + '/'
    else:
        receipt_path, prefix = directory / ('report.json' if args.clinical_report else 'evaluation.json'), ''
    receipt = json.loads(receipt_path.read_text())
    if receipt['status'] != 'complete':
        raise ValueError('Input workflow must have completed')
    inputs = {str(receipt_path.resolve()): sha256(receipt_path)}
    extensions = ['png', 'pdf'] if args.gene_balanced_tables else ['png', 'svg']

    def load(name):
        path = directory / name
        digest = sha256(path)
        if receipt['outputs_sha256'].get(prefix + name) != digest:
            raise ValueError('Output differs from its completed receipt: ' + name)
        inputs[str(path.resolve())] = digest
        return pl.read_parquet(path) if path.suffix == '.parquet' else pl.read_csv(path)

    args.output.mkdir(parents=True)
    descriptions = []

    def save(fig, name, data, description):
        frame = data if isinstance(data, pl.DataFrame) else pl.DataFrame(data)
        frame.write_csv(args.output / (name + '-data.csv'))
        fig.tight_layout()
        for extension in extensions:
            fig.savefig(args.output / (name + '.' + extension), dpi=160, bbox_inches='tight')
        plt.close(fig)
        descriptions.append({'name': name, 'description': description, 'rows': frame.height,
                             'plotted_data': name + '-data.csv'})

    if args.clinical_report:
        table = load('hit-rate-table.csv')
        required = {'representation', 'channel', 'cohort', 'n_alleles', 'n_hits', 'hit_fraction'}
        if not required <= set(table.columns):
            raise ValueError('Clinical hit-rate table lacks expected columns')
        for cohort in table['cohort'].unique(maintain_order=True):
            part = table.filter(pl.col('cohort') == cohort)
            labels = [r['representation'] + '/' + r['channel'] for r in part.iter_rows(named=True)]
            rates = part['hit_fraction'].to_numpy().astype(float)
            valid = np.isfinite(rates)
            if ((rates[valid] < 0) | (rates[valid] > 1)).any():
                raise ValueError('Invalid hit rates')
            fig, ax = plt.subplots(figsize=(max(6, len(labels) * .65), 4))
            bar_panel(ax, labels, rates, scale=100, color='#386b88', ylabel='Imaging hits (%)', title=cohort.replace('_', ' '),
                      annotations=[f"{row['n_hits']}/{row['n_alleles']}" if valid[i] else 'unscored' for i, row in enumerate(part.iter_rows(named=True))],
                      ylim=(0, max(5, float(rates[valid].max() * 100) + 12) if valid.any() else 5))
            save(fig, f'hit-rates-{len(descriptions):02d}', part,
                 'Exact cohort hit rates and hit/eligible counts; no uncertainty intervals inferred.')
        binary = load('binary-statistics.csv')
        labels = [r['representation'] + '/' + r['channel'] + '\n' + r['predictor'] + '/' + r['cohort']
                  for r in binary.iter_rows(named=True)]
        fig, ax = plt.subplots(figsize=(max(7, len(labels) * .28), 4))
        bar_panel(ax, labels, binary['F1'].cast(pl.Float64).to_numpy(), color='#537b43', ylabel='F1', ylim=(0, 1),
                  title='Clinical/predictor agreement on declared cohorts', tick_rotation=90, tick_fontsize=6)
        save(fig, 'clinical-f1', binary, 'F1 from saved confusion counts; significance and missing-label populations remain in the source table.')
    elif args.gene_balanced_tables:
        legend = 'Bars: gene macro-average (= k=1 variant-balanced expectation) with gene-bootstrap 95% CI; hollow circles: pooled. '
        hits = load('hit-rate-table.csv')
        for rule in hits['rule'].unique(maintain_order=True):
            part = hits.filter(pl.col('rule') == rule).sort('pooled_rank')
            labels = [f"{r['representation']}/{r['channel']}\nrank {r['gene_macro_rank']} (pooled {r['pooled_rank']})"
                      for r in part.iter_rows(named=True)]
            top = float(np.nanmax(np.concatenate([part['gene_macro_hi'].to_numpy(), part['pooled'].to_numpy()])))
            fig, ax = plt.subplots(figsize=(max(6, len(labels) * .75), 4.6))
            bar_panel(ax, labels, part['gene_macro'], lo=part['gene_macro_lo'], hi=part['gene_macro_hi'], reference=part['pooled'],
                      scale=100, color='#386b88', ylabel='Imaging hits (%)', bar_label='Gene macro-average (95% CI)',
                      title=part['rule_label'][0], ylim=(0, max(5, top * 100 + 8)), tick_fontsize=7)
            ax.title.set_fontsize(8)
            save(fig, f'hit-rates-{rule}', part, legend + 'Settings ordered by pooled rank; labels give gene-macro and pooled ranks.')
        scores = load('score-summary.csv')
        for metric in scores['metric'].unique(maintain_order=True):
            part = scores.filter(pl.col('metric') == metric).sort('pooled_rank')
            labels = [f"{r['representation']}/{r['channel']}\nrank {r['gene_macro_rank']} (pooled {r['pooled_rank']})"
                      for r in part.iter_rows(named=True)]
            fig, ax = plt.subplots(figsize=(max(6, len(labels) * .75), 4.6))
            bar_panel(ax, labels, part['gene_macro'], lo=part['gene_macro_lo'], hi=part['gene_macro_hi'], reference=part['pooled'],
                      color='#7a5195', ylabel=metric.replace('_', ' '), title=f'{metric} (complete pairs)',
                      bar_label='Gene macro-average (95% CI)', tick_fontsize=7,
                      ylim=(0.5, 0.9) if metric.startswith('xgb') else None)
            if not metric.startswith('xgb'):
                ax.axhline(0, color='black', linewidth=.6)
            save(fig, f'score-{metric}', part, legend + 'Settings ordered by pooled rank.')
        binary = load('binary-statistics.csv').sort('cohort', 'predictor', 'representation', 'channel')
        labels = [r['representation'] + '/' + r['channel'] + '\n' + r['predictor'] + '/' + r['cohort'] for r in binary.iter_rows(named=True)]
        fig, ax = plt.subplots(figsize=(max(7, len(labels) * .28), 4.4))
        bar_panel(ax, labels, binary['gene_weighted_F1'], lo=binary['gene_weighted_F1_lo'], hi=binary['gene_weighted_F1_hi'],
                  reference=binary['pooled_F1'], color='#537b43', ylabel='F1, gene-weighted', ylim=(0, 1.05),
                  bar_label='Gene-weighted F1 (95% CI)',
                  title='Clinical/predictor agreement (gene-weighted F1; * within-gene permutation q<0.05, ** q<0.01)',
                  tick_rotation=90, tick_fontsize=6, annotation_fontsize=7,
                  annotations=[significance_mark(q) for q in binary['within_TP_perm_q'].to_list()])
        save(fig, 'clinical-f1', binary, 'Bars: gene-weighted F1 (each gene weight 1) with gene-bootstrap 95% CI; hollow circles: pooled F1; '
             'stars: within-gene permutation q of the TP count (BH across settings).')
        continuous = load('continuous-statistics.csv').filter(pl.col('tier') == 'coarse').sort('predictor', 'representation', 'channel')
        labels = [r['representation'] + '/' + r['channel'] + '\n' + r['predictor'] for r in continuous.iter_rows(named=True)]
        fig, ax = plt.subplots(figsize=(max(7, len(labels) * .3), 4.4))
        bar_panel(ax, labels, continuous['within_gene_AUROC'], secondary=continuous['gene_weighted_AUROC'],
                  reference=continuous['pooled_AUROC'], color='#ef8a62', ylabel='P vs B AUROC', ylim=(0.3, 1.0),
                  bar_label='Within-gene AUROC',
                  title='Score agreement with coarse labels (bars: within-gene AUROC; * permutation q<0.05, ** q<0.01)',
                  tick_rotation=90, tick_fontsize=6, annotation_fontsize=7,
                  annotations=[significance_mark(q) for q in continuous['within_gene_perm_q'].to_list()])
        ax.axhline(.5, color='black', linewidth=.6)
        save(fig, 'clinical-auroc', continuous, 'Bars: within-gene (stratified) pathogenic-vs-benign AUROC with its within-gene permutation q; '
             'diamonds: gene-weighted AUROC; hollow circles: pooled AUROC (= (rank-biserial+1)/2 of the original MWU table).')
    elif receipt['task'] == 'hpa':
        table = load('display.csv')
        locations = table['hpa_location'].unique(maintain_order=True).to_list()
        channels = table['channel'].unique(maintain_order=True).to_list()
        lookup = {(r['channel'], r['hpa_location']): r['display_mAP_hpa_norm'] for r in table.iter_rows(named=True)}
        values = np.array([[lookup.get((channel, location), np.nan) for location in locations] for channel in channels])
        fig, ax = plt.subplots(figsize=(max(7, len(locations) * .4), max(2, len(channels) * .6)))
        image = ax.imshow(values, aspect='auto', vmin=0, vmax=max(.1, float(np.nanmax(values))), cmap='viridis')
        ax.set_xticks(np.arange(len(locations)), locations, rotation=90)
        ax.set_yticks(np.arange(len(channels)), channels)
        fig.colorbar(image, ax=ax, label='Display normalized mAP (zero floor)')
        save(fig, 'hpa-location-retrieval', table, 'Locations with at least three measured genes; signed scores and pre-display BH family remain in evaluation outputs.')
    else:
        scores, controls = load('scores.parquet'), load('controls.parquet')
        xgb = receipt['task'] == 'xgb'
        score = 'auroc_mean' if xgb else 'mAP_vs_ref_norm'
        control_score = 'auroc' if xgb else score
        threshold = 'null_threshold' if xgb else 'null_threshold_p95'
        data = []
        for index, channel in enumerate(scores['channel'].unique(maintain_order=True)):
            variant, null = scores.filter(pl.col('channel') == channel), controls.filter(pl.col('channel') == channel)
            cutoff, = variant[threshold].unique()
            fig, ax = plt.subplots(figsize=(6, 4))
            bins = np.linspace(0 if xgb else -1, 1, 31)
            ax.hist(variant[score].to_numpy(), bins=bins, alpha=.6, label=f'Variants, n={variant.height}')
            ax.hist(null[control_score].to_numpy(), bins=bins, alpha=.6, label=f'Controls, n={null.height}')
            ax.axvline(cutoff, color='black', linestyle='--', label='Control p95')
            ax.set(xlabel=score, ylabel='Scored comparisons', title=channel)
            ax.legend()
            values = [{'population': name, 'score': r[field], 'channel': channel, 'control_p95': cutoff}
                      for name, part, field in [('variant', variant, score), ('control', null, control_score)]
                      for r in part.iter_rows(named=True)]
            save(fig, f'score-distribution-{index:02d}', values,
                 'Saved observed score distributions and declared control p95. PA final hits also require BH q<0.05.')
    if inputs != {path: sha256(path) for path in inputs}:
        raise ValueError('Input changed while plotting')
    save_json(args.output / 'figures.json', {'schema_version': 1, 'status': 'complete',
        'inputs_sha256': inputs, 'source_sha256': sha256(__file__), 'figures': descriptions,
        'scope': 'Plots of completed explicit public outputs, not a claim of original manuscript asset recovery.',
        'outputs_sha256': {p.name: sha256(p) for p in args.output.iterdir() if p.is_file()}})
    print(json.dumps({'output': str(args.output), 'figures': len(descriptions)}))


if __name__ == '__main__':
    main()
