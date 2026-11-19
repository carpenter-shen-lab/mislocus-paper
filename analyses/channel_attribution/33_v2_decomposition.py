#!/usr/bin/env python3
"""Decompose the v1 -> v2 change in XGB hit rates into the protocol changes (issue #18).

Conditions (per any-rule: lenient and Sidak; strict = complete_pair_all):

* ``A_v1``: run 002 (v1) scores and thresholds.
* ``C_v2_unfiltered_controls``: v2 variant scores (imbalance cap 5, >=2 of 3 training
  plates) with thresholds from *all* v2 control classifiers (same 2-of-3 fold rule,
  no imbalance cap), i.e. change 2 without change 3.
* ``D_v2``: v2 as declared (controls also pass the imbalance cap <= 5).

Each is evaluated on its own cohort and on the alleles shared with the v1 cohort
(same cohort definition), separating cohort growth from score/threshold shifts.
Also writes per-setting thresholds and paired-control hit rates (in sample and
leave-one-control-gene-out) for C. Only classifier AUROCs already produced are
used; nothing is retrained.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v1-report', type=Path, required=True)
    parser.add_argument('--v2-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
        os.environ.setdefault(name, '1')
    import polars as pl
    from prot_loc_benchmark.benchmark.any_rule import control_validation
    from prot_loc_benchmark.benchmark.calibration import batch_thresholds, control_rates, control_units
    from prot_loc_benchmark.benchmark.hits import SETTING, hit_cohorts
    from prot_loc_benchmark.classification.metrics import compute_null_threshold
    from prot_loc_benchmark.workflows.features import save_json, sha256

    def load(report):
        receipt = json.loads((report / 'report.json').read_text())
        out = []
        for d in receipt['input_declarations']:
            base = Path(d['file']).parent
            ident = dict(representation=pl.lit(d['model']), batch=pl.lit(d['batch']))
            out.append((d['model'], d['batch'], base, ident))
        return receipt['details'], out

    details, v1 = load(args.v1_report)
    _, v2 = load(args.v2_report)
    settings = [tuple(s) for s in details['settings']]
    pairs = {k: tuple(v) for k, v in details['biorep_pairs'].items()}
    inputs = {}

    def read(path):
        inputs[str(path)] = sha256(path)
        return pl.read_parquet(path)

    conditions = {}
    conditions['A_v1'] = ([read(b / 'scores.parquet').with_columns(**i) for _, _, b, i in v1],
                          [read(b / 'controls.parquet').with_columns(**i) for _, _, b, i in v1])
    conditions['D_v2'] = ([read(b / 'scores.parquet').with_columns(**i) for _, _, b, i in v2],
                          [read(b / 'controls.parquet').with_columns(**i) for _, _, b, i in v2])
    scores_c, controls_c = [], []
    for _, _, base, ident in v2:
        metrics = read(base / 'classifier-metrics.parquet')
        controls = metrics.filter(pl.col('is_control')).with_columns(**ident)
        thresholds = compute_null_threshold(controls)
        scores = read(base / 'scores.parquet').drop('is_hit', 'reporting_hit', 'null_threshold').with_columns(
            pl.col('channel').replace_strict(thresholds, return_dtype=pl.Float64).alias('null_threshold')).with_columns(**ident)
        scores_c.append(scores)
        controls_c.append(controls)
    conditions['C_v2_unfiltered_controls'] = (scores_c, controls_c)

    summaries, thresholds_out, control_out, logo_out = {}, [], [], []
    for name, (scores, controls) in conditions.items():
        for rule in ['lenient', 'sidak']:
            summaries[name, rule] = hit_cohorts(scores, 'xgb', settings, pairs, all_rule=details['all_rule'],
                                                any_rule=rule, controls=controls)['allele_summary']
        frame = pl.concat([s.select(*SETTING, 'batch', 'null_threshold').unique() for s in scores])
        thresholds_out.append(frame.group_by(SETTING).agg(mean_p95=pl.col('null_threshold').mean(),
                                                         min_p95=pl.col('null_threshold').min(),
                                                         max_p95=pl.col('null_threshold').max()).with_columns(condition=pl.lit(name)))
        n_controls = pl.concat([c.select(*SETTING, 'auroc') for c in controls]).group_by(SETTING).agg(n_control_classifiers=pl.len())
        thresholds_out[-1] = thresholds_out[-1].join(n_controls, on=SETTING)
        units = control_units(controls, 'xgb', pairs)
        sample, held = control_validation(units, 'xgb', settings, rules=('original', 'sidak'))
        strict = control_rates(units, batch_thresholds(units, 'xgb', .95).drop('q'), settings).filter(pl.col('scope') == 'all')
        control_out.append(pl.concat([
            sample.filter(pl.col('pair_name') == 'pooled').select('rule', *SETTING, 'n_units', 'n_hits', 'rate'),
            strict.select(pl.lit('strict').alias('rule'), *SETTING, 'n_units', 'n_hits', 'rate')],
            how='vertical_relaxed').with_columns(condition=pl.lit(name), scope=pl.lit('in_sample')))
        logo_out.append(held.filter(pl.col('gene') == 'pooled').select('rule', *SETTING, 'n_units', 'n_hits', 'rate').with_columns(
            condition=pl.lit(name), scope=pl.lit('leave_one_control_gene_out')))
    v1_cohorts = {c: set(summaries['A_v1', 'lenient'].filter(pl.col('cohort') == c)['allele'])
                  for c in ['any_available', 'complete_pair_any', 'complete_pair_all']}
    rows = []
    for (name, rule), summary in summaries.items():
        cohorts = ['any_available', 'complete_pair_any'] + (['complete_pair_all'] if rule == 'lenient' else [])
        for cohort in cohorts:
            part = summary.filter(pl.col('cohort') == cohort)
            label = 'strict' if cohort == 'complete_pair_all' else rule
            for population, frame in [('own_cohort', part), ('alleles_in_v1_cohort', part.filter(pl.col('allele').is_in(v1_cohorts[cohort])))]:
                agg = frame.group_by(SETTING).agg(n_alleles=pl.len(), n_hits=pl.col('hit').sum(), mean_auroc=pl.col('mean_score').mean())
                rows.append(agg.with_columns(condition=pl.lit(name), rule=pl.lit(label), cohort=pl.lit(cohort),
                                             population=pl.lit(population), hit_rate=pl.col('n_hits') / pl.col('n_alleles')))
    args.output.mkdir(parents=True)
    pl.concat(rows).sort('cohort', 'rule', 'population', 'condition', *SETTING).write_csv(args.output / 'hit-rate-decomposition.csv')
    pl.concat(thresholds_out).sort('condition', *SETTING).write_csv(args.output / 'thresholds.csv')
    pl.concat(control_out + logo_out, how='diagonal_relaxed').sort('scope', 'rule', 'condition', *SETTING).write_csv(
        args.output / 'control-hit-rates.csv')
    save_json(args.output / 'receipt.json', {'schema_version': 1, 'status': 'complete', 'v1_report': str(args.v1_report),
                                            'v2_report': str(args.v2_report), 'inputs_sha256': inputs,
                                            'source_sha256': sha256(Path(__file__).resolve()),
                                            'outputs_sha256': {p.name: sha256(p) for p in sorted(args.output.iterdir()) if p.is_file()}})
    print(json.dumps({'output': str(args.output)}))


if __name__ == '__main__':
    main()
