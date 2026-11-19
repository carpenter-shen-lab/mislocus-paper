#!/usr/bin/env python3
"""Control hit rates of the aggregated ANY/ALL replicate rules and 5% per-rule recalibration.

Reads completed evaluator directories (<scores-root>/<model>/<channel>/<batch>/)
for one task, verifies their receipts, and writes: control hit rates per batch,
pair and rule; the per-batch percentile matching each aggregated rule to alpha
(numerical search, analytic independence value, leave-one-control-gene-out
check); variant hit rates under native and recalibrated thresholds with
gene-bootstrap CIs; ranking stability; and per-allele calls for every condition.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

COHORTS = ['any_available', 'complete_pair_any', 'complete_pair_all']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['xgb', 'pa'], required=True)
    parser.add_argument('--scores-root', type=Path, required=True, help='Directory holding <model>/<channel>/<batch>/ evaluator outputs')
    parser.add_argument('--settings', type=Path, default=ROOT / 'configs/analysis/settings.json')
    parser.add_argument('--biorep-pairs', type=Path, help='JSON pair name -> [batch, batch]; defaults to the released pairs')
    parser.add_argument('--alpha', type=float, default=.05)
    parser.add_argument('--n-boot', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-imbalance-sensitivity', type=float,
                        help='XGB only: also recalibrate on control classifiers passing the variant imbalance cap')
    parser.add_argument('--no-nc-only-sensitivity', action='store_true',
                        help='Skip the sensitivity that calibrates on negative-control (NC) units only')
    parser.add_argument('--reference-report', type=Path, help='Completed 22_report_clinical.py output to check native denominators against')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.max_imbalance_sensitivity is not None and args.task != 'xgb':
        parser.error('--max-imbalance-sensitivity applies to XGB only')
    os.environ.setdefault('POLARS_MAX_THREADS', '4')
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        os.environ[name] = '1'
    import polars as pl
    from prot_loc_benchmark.benchmark import calibration as cal
    from prot_loc_benchmark.config import BIOREP_PAIRS
    from prot_loc_benchmark.workflows.features import save_json, sha256

    sources = [*sorted((ROOT / 'src').rglob('*.py')), Path(__file__)]
    source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    declared = json.loads(args.settings.read_text())
    settings = [tuple(s) for s in declared['settings']]
    all_rule = declared.get('all_rule', 'all_retained_batches')
    input_hashes = {str(args.settings.resolve()): sha256(args.settings)}
    pairs = BIOREP_PAIRS
    if args.biorep_pairs:
        input_hashes[str(args.biorep_pairs.resolve())] = sha256(args.biorep_pairs)
        pairs = {k: tuple(v) for k, v in json.loads(args.biorep_pairs.read_text()).items()}
    batches = [b for pair in pairs.values() for b in pair]

    scores, controls = [], []
    for model, channel in settings:
        for batch in batches:
            directory = args.scores_root / model / channel / batch
            receipt_path = directory / 'evaluation.json'
            receipt = json.loads(receipt_path.read_text())
            if receipt.get('status') != 'complete' or receipt['task'] != args.task or receipt['batches'] != [batch]:
                raise ValueError(f'Incomplete or mismatched evaluation: {directory}')
            if not {'scores.parquet', 'controls.parquet'} <= set(receipt['outputs_sha256']):
                raise ValueError('Completed evaluation must bind scores and controls')
            input_hashes[str(receipt_path.resolve())] = sha256(receipt_path)
            for filename in ['scores.parquet', 'controls.parquet']:
                digest = sha256(directory / filename)
                if digest != receipt['outputs_sha256'][filename]:
                    raise ValueError('Changed evaluator output: ' + str(directory / filename))
                input_hashes[str((directory / filename).resolve())] = digest
            for target, filename in [(scores, 'scores.parquet'), (controls, 'controls.parquet')]:
                frame = pl.read_parquet(directory / filename)
                frame = frame.filter(pl.col('channel') == channel) if 'channel' in frame.columns else frame
                if frame.is_empty():
                    raise ValueError(f'No {filename} rows for {model}/{channel}/{batch}')
                target.append(frame.with_columns(representation=pl.lit(model), channel=pl.lit(channel), batch=pl.lit(batch)))

    threshold_column = cal.NATIVE[args.task]['threshold']
    native = pl.concat([f.select('representation', 'channel', 'batch', threshold_column).unique() for f in scores])
    if native.select('representation', 'channel', 'batch').is_duplicated().any():
        raise ValueError('More than one native threshold per setting/batch')
    unit_sets = {'native': cal.control_units(controls, args.task, pairs)}
    if args.max_imbalance_sensitivity is not None:
        unit_sets['imbalance_capped'] = cal.control_units(controls, args.task, pairs,
                                                          max_imbalance=args.max_imbalance_sensitivity)
    if not args.no_nc_only_sensitivity:
        unit_sets['nc_only'] = unit_sets['native'].filter(pl.col('category') == 'NC')
    recomputed = cal.batch_thresholds(unit_sets['native'], args.task, .95).drop('q').join(
        native, on=['representation', 'channel', 'batch'], how='full', coalesce=True)
    if recomputed['threshold'].null_count() or recomputed[threshold_column].null_count() or \
            not (recomputed['threshold'] == recomputed[threshold_column]).all():
        raise ValueError('Control p95 does not reproduce the producer thresholds; calibration provenance differs')

    # Conditions: native per-batch p95 and per-rule matched percentiles (per control population).
    thresholds, calibration_rows, logo_rows, control_tables = [], [], [], []
    def add_condition(name, units, q_by_setting, rule, population):
        frame = pl.concat([
            cal.batch_thresholds(units.filter((pl.col('representation') == m) & (pl.col('channel') == c)), args.task, q)
            for (m, c), q in q_by_setting.items()
        ]).with_columns(condition=pl.lit(name), target_rule=pl.lit(rule), control_population=pl.lit(population))
        thresholds.append(frame)
        rates = cal.control_rates(units, frame.drop('q', 'condition', 'target_rule', 'control_population'), settings)
        control_tables.append(rates.with_columns(condition=pl.lit(name), control_population=pl.lit(population)))
    for population, units in unit_sets.items():
        prefix = '' if population == 'native' else population + '_'
        add_condition(prefix + 'per_batch_p95', units, dict.fromkeys(settings, .95), 'none', population)
        at95 = cal.control_rates(units, cal.batch_thresholds(units, args.task, .95).drop('q'), settings)
        independent = cal.independence_prediction(at95)
        for rule in cal.RULES:
            fitted = cal.calibrate_percentile(units, args.task, settings, rule, alpha=args.alpha)
            add_condition(prefix + 'matched_' + rule, units, dict(zip(fitted.select('representation', 'channel').iter_rows(), fitted['q'])), rule, population)
            analytic_q = cal.analytic_percentile(rule, args.alpha)
            at_analytic = cal.control_rates(units, cal.batch_thresholds(units, args.task, analytic_q).drop('q'), settings).filter(
                pl.col('scope') == rule).select('representation', 'channel', pl.col('rate').alias('rate_at_analytic_q'))
            logo = cal.leave_one_gene_out(units, args.task, settings, rule, alpha=args.alpha)
            logo_rows.append(logo.with_columns(control_population=pl.lit(population)))
            logo_summary = logo.group_by('representation', 'channel').agg(
                logo_held_out_units=pl.col('n_units').sum(), logo_held_out_hits=pl.col('n_hits').sum(),
                logo_q_min=pl.col('q').min(), logo_q_max=pl.col('q').max()).with_columns(
                logo_held_out_rate=pl.col('logo_held_out_hits') / pl.col('logo_held_out_units'))
            observed = at95.filter(pl.col('scope') == rule).select('representation', 'channel', pl.col('rate').alias('observed_rate_at_p95'))
            calibration_rows.append(fitted.join(observed, on=['representation', 'channel']).join(
                independent.select('representation', 'channel', pl.col(rule + '_independent').alias('independent_rate_at_p95')),
                on=['representation', 'channel']).join(at_analytic, on=['representation', 'channel']).join(
                logo_summary, on=['representation', 'channel']).with_columns(
                analytic_q=pl.lit(analytic_q), alpha=pl.lit(args.alpha), control_population=pl.lit(population)))
    thresholds = pl.concat(thresholds).join(native, on=['representation', 'channel', 'batch'])
    calibration = pl.concat(calibration_rows, how='diagonal_relaxed')
    control_rates = pl.concat(control_tables)

    # Variant cohorts per condition, with the existing hit_cohorts logic and filters.
    summaries, denominators = [], []
    for condition in thresholds['condition'].unique(maintain_order=True):
        frame = thresholds.filter(pl.col('condition') == condition).select('representation', 'channel', 'batch', 'threshold')
        cohorts = cal.recalibrated_cohorts(scores, args.task, settings, frame, pairs, all_rule=all_rule)
        summaries.append(cohorts['allele_summary'].with_columns(condition=pl.lit(condition)))
        denominators.append(cohorts['denominators'].with_columns(condition=pl.lit(condition)))
    alleles = pl.concat(summaries)
    denominators = pl.concat(denominators)
    reference_check = None
    if args.reference_report:
        path = args.reference_report / 'hit-rate-table.csv'
        input_hashes[str(path.resolve())] = sha256(path)
        reference = pl.read_csv(path)
        joined = denominators.filter(pl.col('condition') == 'per_batch_p95').join(
            reference, on=['representation', 'channel', 'cohort'], how='full', coalesce=True, suffix='_reference')
        reference_check = bool(joined.height == reference.height and (joined['n_alleles'] == joined['n_alleles_reference']).all()
                               and (joined['n_hits'] == joined['n_hits_reference']).all())
        if not reference_check:
            raise ValueError('Native-threshold denominators do not reproduce the reference hit-rate table')

    comparisons = []
    for prefix in ['' if population == 'native' else population + '_' for population in unit_sets]:
        base, m_any, m_all = prefix + 'per_batch_p95', prefix + 'matched_any', prefix + 'matched_all'
        comparisons += [((base, 'any_available'), (m_any, 'any_available')),
                        ((base, 'complete_pair_any'), (m_any, 'complete_pair_any')),
                        ((base, 'complete_pair_all'), (m_all, 'complete_pair_all')),
                        ((base, 'complete_pair_any'), (base, 'complete_pair_all')),
                        ((m_any, 'complete_pair_any'), (m_all, 'complete_pair_all')),
                        ((base, 'any_available'), (m_all, 'complete_pair_all'))]
    boot = cal.gene_bootstrap(alleles, settings, n_boot=args.n_boot, seed=args.seed, comparisons=comparisons)
    rule_of = {row['condition']: row['target_rule'] for row in thresholds.select('condition', 'target_rule').unique().iter_rows(named=True)}
    hit_rates = boot['hit_rates'].with_columns(
        target_rule=pl.col('condition').replace_strict(rule_of),
        cohort_rule=pl.col('cohort').replace_strict(cal.COHORT_RULE)).with_columns(
        calibration_matches_cohort=(pl.col('target_rule') == pl.col('cohort_rule')) | (pl.col('target_rule') == 'none'))
    pooled = control_rates.filter(pl.col('scope').is_in(list(cal.RULES))).select(
        'condition', 'representation', 'channel', pl.col('scope').alias('cohort_rule'),
        pl.col('rate').alias('control_rate'), pl.col('n_units').alias('control_units'))
    hit_rates = hit_rates.join(pooled, on=['condition', 'representation', 'channel', 'cohort_rule'], how='left').with_columns(
        excess_over_control=pl.col('hit_rate') - pl.col('control_rate'))

    args.output.mkdir(parents=True)
    unit_sets['native'].write_parquet(args.output / 'control-units.parquet')
    thresholds.sort('condition', 'representation', 'channel', 'batch').write_csv(args.output / 'thresholds.csv')
    control_rates.sort('condition', 'representation', 'channel', 'scope', 'group').write_csv(args.output / 'control-hit-rates.csv')
    calibration.sort('control_population', 'rule', 'representation', 'channel').write_csv(args.output / 'calibration.csv')
    pl.concat(logo_rows).write_csv(args.output / 'logo-folds.csv')
    hit_rates.sort('condition', 'cohort', 'rank').write_csv(args.output / 'variant-hit-rates.csv')
    boot['ranking'].write_csv(args.output / 'ranking-stability.csv')
    alleles.with_columns(task=pl.lit(args.task), gene=cal.gene_of(pl.col('allele')),
                         target_rule=pl.col('condition').replace_strict(rule_of)).select(
        'task', 'condition', 'target_rule', 'cohort', 'representation', 'channel', 'allele', 'gene', 'hit',
        'n_batches', 'mean_score').sort('condition', 'cohort', 'representation', 'channel', 'allele').write_parquet(
        args.output / 'calibrated-hits.parquet')
    if input_hashes != {name: sha256(name) for name in input_hashes}:
        raise ValueError('Inputs changed during calibration')
    if source_hashes != {str(p.relative_to(ROOT)): sha256(p) for p in sources}:
        raise ValueError('Sources changed during calibration')
    details = {
        'task': args.task, 'settings': settings, 'biorep_pairs': pairs, 'all_rule': all_rule, 'alpha': args.alpha,
        'n_boot': args.n_boot, 'seed': args.seed, 'percentile_grid': [min(cal.DEFAULT_GRID), max(cal.DEFAULT_GRID), 0.0005],
        'max_imbalance_sensitivity': args.max_imbalance_sensitivity, 'control_populations': list(unit_sets),
        'reference_denominators_match': reference_check,
        'n_genes_bootstrapped': boot['genes'].height,
        'policy': ('Control units are NC/PC well-vs-well null comparisons matched across the two batches of a pair by allele, '
                   'platemap position and wells; ANY/ALL rates use units scored in both batches and in every setting. '
                   'Recalibration keeps batch-specific thresholds (native quantile method of each batch\'s own controls) and '
                   'searches one percentile q per setting and rule: the smallest q on the grid whose pooled aggregated control '
                   'hit rate is <= alpha. PA keeps the BH gate for controls (control-family q) and variants. '
                   'Sensitivities recalibrate on NC units only (nc_only_*) and, for XGB, on control classifiers within '
                   'the variant imbalance cap (imbalance_capped_*); native-population conditions are the protocol.'),
    }
    save_json(args.output / 'report.json', {
        'schema_version': 1, 'status': 'complete', 'kind': 'hit-rule-calibration', 'details': details,
        'inputs_sha256': input_hashes, 'source_sha256': source_hashes,
        'runtime': {name: importlib.metadata.version(name) for name in ['polars', 'numpy']},
        'outputs_sha256': {p.name: sha256(p) for p in sorted(args.output.iterdir()) if p.is_file()}})
    print(json.dumps({'output': str(args.output), 'task': args.task, 'conditions': sorted(rule_of),
                      'reference_denominators_match': reference_check}, indent=2))


if __name__ == '__main__':
    main()
