#!/usr/bin/env python3
"""Pre-declared family-wise fixes of the any-batch hit rule (issue #6 follow-up).

Applies the rules declared in configs/analysis/any_rule_fixes.json (Sidak
per-batch percentile; Fisher/Stouffer combined empirical-control test) to one
task's completed evaluator outputs. Reports control validation (in sample and
leave-one-control-gene-out) on the paired control units, variant hit rates
with gene-bootstrap CIs, ranks and Kendall tau against the original, strict and
matched-5% rules, and author-positive (L0_author) agreement.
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

RULES = ['sidak', 'fisher', 'stouffer']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=['xgb', 'pa'], required=True)
    parser.add_argument('--scores-root', type=Path, required=True, help='Directory holding <model>/<channel>/<batch>/ evaluator outputs')
    parser.add_argument('--settings', type=Path, default=ROOT / 'configs/analysis/settings.json')
    parser.add_argument('--rules', type=Path, default=ROOT / 'configs/analysis/any_rule_fixes.json')
    parser.add_argument('--biorep-pairs', type=Path, help='JSON pair name -> [batch, batch]; defaults to the released pairs')
    parser.add_argument('--labels', type=Path, help='localization_labels.csv with the declared author label column')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.setdefault('POLARS_MAX_THREADS', '4')
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        os.environ[name] = '1'
    import polars as pl
    from prot_loc_benchmark.benchmark import any_rule as ar
    from prot_loc_benchmark.benchmark import calibration as cal
    from prot_loc_benchmark.benchmark.hits import hit_cohorts
    from prot_loc_benchmark.config import BIOREP_PAIRS
    from prot_loc_benchmark.workflows.features import save_json, sha256

    sources = [*sorted((ROOT / 'src').rglob('*.py')), Path(__file__)]
    source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    declared = json.loads(args.rules.read_text())
    alpha = declared['alpha']
    boot = declared['reporting']['bootstrap']
    settings = [tuple(s) for s in json.loads(args.settings.read_text())['settings']]
    input_hashes = {str(p.resolve()): sha256(p) for p in [args.settings, args.rules]}
    pairs = BIOREP_PAIRS
    if args.biorep_pairs:
        input_hashes[str(args.biorep_pairs.resolve())] = sha256(args.biorep_pairs)
        pairs = {k: tuple(v) for k, v in json.loads(args.biorep_pairs.read_text()).items()}
    batches = [b for pair in pairs.values() for b in pair]

    scores, controls = [], []
    for model, channel in settings:
        for batch in batches:
            directory = args.scores_root / model / channel / batch
            receipt = json.loads((directory / 'evaluation.json').read_text())
            if receipt.get('status') != 'complete' or receipt['task'] != args.task or receipt['batches'] != [batch]:
                raise ValueError(f'Incomplete or mismatched evaluation: {directory}')
            input_hashes[str((directory / 'evaluation.json').resolve())] = sha256(directory / 'evaluation.json')
            for filename, target in [('scores.parquet', scores), ('controls.parquet', controls)]:
                digest = sha256(directory / filename)
                if digest != receipt['outputs_sha256'][filename]:
                    raise ValueError('Changed evaluator output: ' + str(directory / filename))
                input_hashes[str((directory / filename).resolve())] = digest
                frame = pl.read_parquet(directory / filename)
                frame = frame.filter(pl.col('channel') == channel) if 'channel' in frame.columns else frame
                target.append(frame.with_columns(representation=pl.lit(model), channel=pl.lit(channel), batch=pl.lit(batch)))

    units = cal.control_units(controls, args.task, pairs)
    native = pl.concat([f.select('representation', 'channel', 'batch', cal.NATIVE[args.task]['threshold']).unique() for f in scores])
    check = cal.batch_thresholds(units, args.task, 1 - alpha).drop('q').join(native, on=['representation', 'channel', 'batch'])
    if check.height != native.height or not (check['threshold'] == check[cal.NATIVE[args.task]['threshold']]).all():
        raise ValueError('Control p95 does not reproduce the producer thresholds')

    # Control validation on the paired units (in sample and LOGO).
    control_rates, control_logo = ar.control_validation(units, args.task, settings, alpha=alpha)

    # Reference conditions: original (native p95), strict (native p95, complete_pair_all) and #6 matched-5%.
    native_cohorts = cal.recalibrated_cohorts(scores, args.task, settings, check.select('representation', 'channel', 'batch', 'threshold'), pairs)
    reference = native_cohorts['allele_summary']
    fitted = cal.calibrate_percentile(units, args.task, settings, 'any', alpha=alpha)
    matched_thresholds = pl.concat([
        cal.batch_thresholds(units.filter((pl.col('representation') == m) & (pl.col('channel') == c)), args.task, q).drop('q')
        for (m, c), q in zip(fitted.select('representation', 'channel').iter_rows(), fitted['q'])])
    matched = cal.recalibrated_cohorts(scores, args.task, settings, matched_thresholds, pairs)['allele_summary']
    columns = ['condition', 'cohort', 'representation', 'channel', 'allele', 'hit']
    conditions = [
        reference.filter(pl.col('cohort').is_in(list(ar.COHORTS))).with_columns(condition=pl.lit('original')).select(columns),
        reference.filter(pl.col('cohort') == 'complete_pair_all').with_columns(condition=pl.lit('strict')).select(columns),
        matched.filter(pl.col('cohort').is_in(list(ar.COHORTS))).with_columns(condition=pl.lit('matched_5pct')).select(columns),
    ]

    # Declared rules on exactly the same cohort membership.
    rows = ar.cohort_batches(scores, args.task, settings, pairs)
    replay = ar.rule_calls(rows, units, args.task, 'original', alpha).rename({'id': 'allele'})
    expected = reference.filter(pl.col('cohort').is_in(list(ar.COHORTS))).select('cohort', 'representation', 'channel', 'allele', 'hit')
    joined = replay.join(expected, on=['cohort', 'representation', 'channel', 'allele'], how='full', coalesce=True, suffix='_reference')
    if joined.height != expected.height or joined['hit'].null_count() or not (joined['hit'] == joined['hit_reference']).all():
        raise ValueError('Any-rule replay at p95 does not reproduce hit_cohorts')
    details = []
    for rule in RULES:
        calls = ar.rule_calls(rows, units, args.task, rule, alpha).rename({'id': 'allele'})
        details.append(calls.with_columns(condition=pl.lit(rule)))
        conditions.append(calls.with_columns(condition=pl.lit(rule)).select(columns))
    alleles = pl.concat(conditions)

    comparisons = []
    for cohort in ar.COHORTS:
        for rule in [*RULES, 'matched_5pct']:
            comparisons += [((rule, cohort), ('original', cohort)), ((rule, cohort), ('strict', 'complete_pair_all'))]
            if rule != 'matched_5pct':
                comparisons.append(((rule, cohort), ('matched_5pct', cohort)))
        comparisons += [(('sidak', cohort), ('fisher', cohort)), (('sidak', cohort), ('stouffer', cohort)),
                        (('original', cohort), ('strict', 'complete_pair_all'))]
    result = cal.gene_bootstrap(alleles, settings, n_boot=boot['n_boot'], seed=boot['seed'], level=boot['level'],
                                comparisons=comparisons)

    labels_table = None
    if args.labels:
        input_hashes[str(args.labels.resolve())] = sha256(args.labels)
        if sha256(args.labels) != declared['inputs']['author_labels_sha256']:
            raise ValueError('Author labels differ from the declared frozen file')
        column = declared['inputs']['author_label_column']
        labels = pl.read_csv(args.labels, infer_schema_length=0).filter(pl.col(column).is_in(['0.0', '1.0', '0', '1'])).select(
            'allele', pl.col(column).cast(pl.Float64).cast(pl.Int64).alias('label'))
        labels_table = ar.author_label_table(alleles, labels)

    args.output.mkdir(parents=True)
    control_rates.write_csv(args.output / 'control-validation.csv')
    control_logo.write_csv(args.output / 'control-logo.csv')
    result['hit_rates'].write_csv(args.output / 'variant-hit-rates.csv')
    result['ranking'].write_csv(args.output / 'ranking-stability.csv')
    if labels_table is not None:
        labels_table.write_csv(args.output / 'author-positives.csv')
    alleles.with_columns(task=pl.lit(args.task)).sort('condition', 'cohort', 'representation', 'channel', 'allele').write_parquet(
        args.output / 'calls.parquet')
    pl.concat(details, how='diagonal_relaxed').write_parquet(args.output / 'rule-details.parquet')
    if input_hashes != {name: sha256(name) for name in input_hashes}:
        raise ValueError('Inputs changed during the analysis')
    if source_hashes != {str(p.relative_to(ROOT)): sha256(p) for p in sources}:
        raise ValueError('Sources changed during the analysis')
    save_json(args.output / 'report.json', {
        'schema_version': 1, 'status': 'complete', 'kind': 'any-rule-fixes', 'task': args.task,
        'declared_rules': declared['rules'], 'alpha': alpha, 'bootstrap': boot, 'settings': settings,
        'matched_5pct_q': dict(zip(['/'.join(s) for s in fitted.select('representation', 'channel').iter_rows()], fitted['q'].to_list())),
        'checks': {'producer_thresholds_reproduced': True, 'p95_any_replay_matches_hit_cohorts': True},
        'inputs_sha256': input_hashes, 'source_sha256': source_hashes,
        'runtime': {name: importlib.metadata.version(name) for name in ['polars', 'numpy', 'scipy']},
        'outputs_sha256': {p.name: sha256(p) for p in sorted(args.output.iterdir()) if p.is_file()}})
    print(json.dumps({'output': str(args.output), 'task': args.task}))


if __name__ == '__main__':
    main()
