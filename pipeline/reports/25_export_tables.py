#!/usr/bin/env python3
"""Export readable CSV and LaTeX tables from a completed explicit-score or hit-rule calibration report."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tex(value):
    if value == '':
        return '--'
    escapes = {'\\': r'\textbackslash{}', '&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#',
               '_': r'\_', '{': r'\{', '}': r'\}', '~': r'\textasciitilde{}', '^': r'\textasciicircum{}'}
    return ''.join(escapes.get(c, c) for c in value)


TEXT_FIELDS = ['representation', 'channel', 'predictor', 'cohort', 'tier', 'condition', 'scope', 'group', 'rule',
               'target_rule', 'control_population', 'left_condition', 'left_cohort', 'right_condition', 'right_cohort']
COUNT_FIELDS = ['n_alleles', 'n_hits', 'labelled_alleles', 'n_pathogenic', 'n_benign', 'n_units', 'rank',
                'calibration_units', 'calibration_hits', 'logo_held_out_units', 'logo_held_out_hits']
PERCENTILE_FIELDS = ['q', 'analytic_q', 'logo_q_min', 'logo_q_max']
SCHEMAS = {
    'clinical': {'hit-rate-table.csv': ['representation', 'channel', 'cohort', 'n_alleles', 'n_hits', 'hit_fraction'],
        'binary-statistics.csv': ['representation', 'channel', 'predictor', 'cohort', 'labelled_alleles', 'precision', 'recall', 'F1', 'fisher_p', 'fisher_q'],
        'continuous-statistics.csv': ['representation', 'channel', 'predictor', 'tier', 'n_pathogenic', 'n_benign', 'pathogenic_mean', 'benign_mean', 'MWU_p', 'MWU_q']},
    # Issue #6: aggregated-rule control hit rates and per-rule 5% recalibration (26_calibrate_hit_rules.py).
    'hit-rule-calibration': {
        'control-hit-rates.csv': ['condition', 'representation', 'channel', 'scope', 'group', 'n_units', 'n_hits', 'rate'],
        'calibration.csv': ['control_population', 'rule', 'representation', 'channel', 'q', 'analytic_q', 'calibration_rate',
                            'observed_rate_at_p95', 'independent_rate_at_p95', 'logo_held_out_rate', 'logo_q_min', 'logo_q_max'],
        'variant-hit-rates.csv': ['condition', 'cohort', 'representation', 'channel', 'n_alleles', 'n_hits', 'hit_rate',
                                  'ci_low', 'ci_high', 'rank', 'p_top1', 'p_top3', 'gap_to_best_other', 'control_rate'],
        'ranking-stability.csv': ['left_condition', 'left_cohort', 'right_condition', 'right_cohort', 'tau_b',
                                  'tau_ci_low', 'tau_ci_high', 'top1_agreement']},
}


def number(value, field):
    if value == '' or field in TEXT_FIELDS:
        return tex(value)
    try:
        v = float(value)
    except ValueError:
        return tex(value)
    if not math.isfinite(v):
        if field == 'MH_OR':  # undefined (0/0) or infinite odds ratio within genes
            return r'$\infty$' if v > 0 else '--'
        raise ValueError('Nonfinite table statistic')
    if field in COUNT_FIELDS or field.startswith('n_') \
            or field.endswith(('_rank', '_n_hits', '_genes', 'rank_gain_vs_pooled', 'within_TP')):
        return str(int(v))
    if field in PERCENTILE_FIELDS:
        return f'{v:.4f}'
    return f'{v:.3g}' if field.endswith(('_p', '_q')) else f'{v:.3f}'


def write_tex(path, fields, rows, note):
    lines = ['% Derived display only; complete precision and denominators remain in the CSV.',
        '% ' + note, r'\begin{tabular}{' + 'l' * len(fields) + '}',
        ' & '.join(tex(field) for field in fields) + r' \\', r'\hline']
    lines += [' & '.join(number('' if row[field] is None else str(row[field]), field) for field in fields) + r' \\' for row in rows]
    lines.append(r'\end{tabular}')
    Path(path).write_text('\n'.join(lines) + '\n')


GENE_BALANCED_DISPLAY = {
    'hit-rate-table': ['rule', 'representation', 'channel', 'n_alleles', 'n_genes', 'gene_macro', 'gene_macro_lo', 'gene_macro_hi',
                       'gene_macro_rank', 'pooled', 'pooled_n_hits', 'pooled_rank'],
    'score-summary': ['metric', 'representation', 'channel', 'gene_macro', 'gene_macro_lo', 'gene_macro_hi', 'gene_macro_rank',
                      'pooled', 'pooled_lo', 'pooled_hi', 'pooled_rank'],
    'binary-statistics': ['predictor', 'cohort', 'representation', 'channel', 'informative_genes', 'MH_OR', 'within_TP_perm_q',
                          'gene_weighted_F1', 'gene_weighted_F1_lo', 'gene_weighted_F1_hi', 'pooled_F1', 'pooled_fisher_q'],
    'continuous-statistics': ['predictor', 'tier', 'representation', 'channel', 'informative_genes', 'within_gene_AUROC',
                              'within_gene_perm_q', 'gene_weighted_AUROC', 'gene_weighted_AUROC_lo', 'gene_weighted_AUROC_hi',
                              'pooled_AUROC', 'pooled_MWU_q'],
}


def export_gene_balanced(source: Path, output: Path):
    """Main tables from a completed 27_gene_balanced_tables.py run: gene macro first, pooled beside it."""
    import polars as pl
    from prot_loc_benchmark.benchmark import gene_balanced_export as gbx
    receipt_path = source / 'receipt.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('status') != 'complete':
        raise ValueError('A completed gene-balanced run is required')
    frames = {}
    for name in ['balanced-metrics.csv', 'clinical-balanced.csv', 'clinical-within-gene.csv', 'extra-hits-balanced.csv']:
        if name not in receipt['outputs_sha256']:
            continue
        if sha(source / name) != receipt['outputs_sha256'][name]:
            raise ValueError('Changed gene-balanced output: ' + name)
        frames[name] = pl.read_csv(source / name, infer_schema_length=None)
    tables = {'hit-rate-table': gbx.hit_rate_table(frames['balanced-metrics.csv'], frames.get('extra-hits-balanced.csv')),
              'score-summary': gbx.score_table(frames['balanced-metrics.csv']),
              'binary-statistics': gbx.binary_table(frames['clinical-within-gene.csv'], frames['clinical-balanced.csv']),
              'continuous-statistics': gbx.continuous_table(frames['clinical-within-gene.csv'], frames['clinical-balanced.csv'])}
    # Protocol v2 (issue #18): the reports' ANY cohorts may already use the Sidak rule; label rows by the rule they used.
    any_rules = receipt.get('policy', {}).get('any_rule', {})
    sidak = [task for task, rule in any_rules.items() if rule == 'sidak']
    if sidak:
        relabel = {'original_any_available': ('sidak_any_available', 'ANY batch, all shared alleles (Sidak rule, protocol v2)'),
                   'original_any_complete_pair': ('sidak_any_complete_pair', 'ANY batch, complete pairs (Sidak rule, protocol v2)'),
                   'original_all_strict': ('strict_all', 'ALL retained batches, complete pairs (strict all-batches rule, per-batch p95)')}
        hits = tables['hit-rate-table']
        for old, (new, label) in relabel.items():
            mask = pl.col('task').is_in(sidak) & (pl.col('rule') == old)
            hits = hits.with_columns(rule=pl.when(mask).then(pl.lit(new)).otherwise(pl.col('rule')),
                                     rule_label=pl.when(mask).then(pl.lit(label)).otherwise(pl.col('rule_label')))
        tables['hit-rate-table'] = hits
    output.mkdir(parents=True)
    note = ('Primary: gene macro-average (= k=1 variant-balanced expectation) with gene-bootstrap 95% CI; pooled beside it. '
            'Clinical: within-gene permutation statistics first, then gene-weighted and pooled.')
    for task in sorted(set(tables['hit-rate-table']['task'])):
        (output / task).mkdir()
        for name, table in tables.items():
            part = table.filter(pl.col('task') == task)
            part.write_csv(output / task / (name + '.csv'))
            write_tex(output / task / (name + '.tex'), GENE_BALANCED_DISPLAY[name], part.to_dicts(), note)
    (output / 'export.json').write_text(json.dumps({'schema_version': 1, 'status': 'complete', 'weighting': 'gene_macro',
        'gene_balanced_receipt_sha256': sha(receipt_path), 'source_code_sha256': sha(__file__),
        'display_policy': 'Three decimal places; p/q three significant digits; missing statistics --; ' + note,
        'outputs_sha256': {str(p.relative_to(output)): sha(p) for p in sorted(output.rglob('*')) if p.is_file()}}, indent=2) + '\n')
    print(json.dumps({'output': str(output), 'tables': len(tables)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--report', type=Path, help='Completed 22_report_clinical.py output directory')
    source.add_argument('--calibration-report', type=Path, help='Completed 26_calibrate_hit_rules.py output directory')
    source.add_argument('--gene-balanced', type=Path, help='Completed 27_gene_balanced_tables.py output directory')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.gene_balanced:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
        return export_gene_balanced(args.gene_balanced, args.output)
    report = args.report or args.calibration_report
    kind = 'clinical' if args.report else 'hit-rule-calibration'
    receipt_path = report / 'report.json'
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('status') != 'complete' or receipt.get('kind', 'clinical') != kind:
        raise ValueError(f'A completed {kind} report is required')
    policy = receipt['details']['cohort_policy' if kind == 'clinical' else 'policy']
    tables = []
    for name, fields in SCHEMAS[kind].items():
        path = report / name
        if sha(path) != receipt['outputs_sha256'][name]:
            raise ValueError('Changed report table: ' + name)
        with path.open() as stream:
            reader = csv.DictReader(stream)
            if not set(fields) <= set(reader.fieldnames):
                raise ValueError('Missing expected table fields: ' + name)
            rows = list(reader)
        tables.append((name, fields, rows, sha(path)))
    args.output.mkdir(parents=True)
    for name, fields, rows, digest in tables:
        shutil.copyfile(report / name, args.output / name)
        lines = ['% Derived display only; complete precision and denominators remain in the CSV.',
            '% ' + policy, r'\begin{tabular}{' + 'l' * len(fields) + '}',
            ' & '.join(tex(field) for field in fields) + r' \\', r'\hline']
        lines += [' & '.join(number(row[field], field) for field in fields) + r' \\' for row in rows]
        lines.append(r'\end{tabular}')
        (args.output / (Path(name).stem + '.tex')).write_text('\n'.join(lines) + '\n')
    export = {'schema_version': 1, 'status': 'complete', **({} if kind == 'clinical' else {'kind': kind}),
        'report_receipt_sha256': sha(receipt_path), 'source_code_sha256': sha(__file__),
        'display_policy': 'Three decimal places; p/q three significant digits; missing statistics --; no inherited bolding or rank claims.',
        'outputs_sha256': {p.name: sha(p) for p in args.output.iterdir() if p.is_file()}}
    (args.output / 'export.json').write_text(json.dumps(export, indent=2) + '\n')
    print(json.dumps({'output': str(args.output), 'tables': len(tables)}))


if __name__ == '__main__':
    main()
