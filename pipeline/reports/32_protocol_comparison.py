#!/usr/bin/env python3
"""Protocol T4 v1 vs v2 comparison (issue #18).

Inputs are completed ``22_report_clinical.py`` reports per protocol and task;
the score and control tables those reports bound are re-read (hash-checked
against each evaluation receipt). For both protocols, hit cohorts are re-derived
under the lenient and the Sidak any-batch rules (the strict ALL rule is the
``complete_pair_all`` cohort), so the effect of the hit rule (change 1) can be
separated from the eligibility changes (2-3). Outputs:

* ``coverage.csv``: alleles per cohort, L0_author positives/negatives in cohort;
* ``control-validation.csv`` / ``control-logo.csv``: aggregated control hit
  rates of paired control units per rule, in sample and leave-one-control-gene-out;
* ``hit-rates.csv`` / ``ranking.csv``: gene-bootstrap CIs, ranks, P(top-3),
  gap to the best other setting, Kendall tau-b between conditions;
* ``score-summary.csv``: pooled and gene-macro mean score per setting;
* ``clinvar.csv``: pooled and within-gene ClinVar agreement of hit calls and scores;
* ``author-labels.csv``: L0_author positives called and precision.
No score or producer threshold is recomputed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

COHORTS = ['any_available', 'complete_pair_any', 'complete_pair_all']
CONDITIONS = {  # condition suffix -> (any_rule, cohorts kept)
    'lenient': ('lenient', ['any_available', 'complete_pair_any']),
    'sidak': ('sidak', ['any_available', 'complete_pair_any']),
    'strict': ('lenient', ['complete_pair_all']),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', nargs=3, action='append', required=True, metavar=('PROTOCOL', 'TASK', 'DIRECTORY'))
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--label-tier', default='L0_author')
    parser.add_argument('--boot', type=int, default=2000)
    parser.add_argument('--perm', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ.setdefault(name, '1')
    import numpy as np
    import polars as pl
    from scipy.stats import fisher_exact
    from prot_loc_benchmark.benchmark import gene_balanced as gb
    from prot_loc_benchmark.benchmark.any_rule import author_label_table, control_validation
    from prot_loc_benchmark.benchmark.calibration import (batch_thresholds, control_rates, control_units,
                                                          gene_bootstrap)
    from prot_loc_benchmark.benchmark.hits import hit_cohorts
    from prot_loc_benchmark.workflows.features import save_json, sha256

    inputs = {str(args.labels.resolve()): sha256(args.labels)}
    labels = pl.read_csv(args.labels, infer_schema_length=None)
    author = labels.filter(pl.col(args.label_tier).is_not_null()).select(
        'allele', pl.col(args.label_tier).cast(pl.Int64).alias('label'))
    coverage, alleles_all, validation, logo, clinvar = [], [], [], [], []
    settings_by_task = {}
    for protocol, task, directory in args.report:
        directory = Path(directory)
        receipt = json.loads((directory / 'report.json').read_text())
        if receipt.get('status') != 'complete' or receipt['details']['task'] != task:
            raise ValueError(f'{directory}: not a completed {task} report')
        inputs[str((directory / 'report.json').resolve())] = sha256(directory / 'report.json')
        details = receipt['details']
        settings = [tuple(s) for s in details['settings']]
        if settings_by_task.setdefault(task, settings) != settings:
            raise ValueError('Both protocols must declare the same settings')
        pairs = {k: tuple(v) for k, v in details['biorep_pairs'].items()}
        frames, controls = [], []
        for declaration in receipt['input_declarations']:
            score_path = Path(declaration['file'])
            evaluation = json.loads((score_path.parent / 'evaluation.json').read_text())
            for name in ['scores.parquet', 'controls.parquet']:
                path = score_path.parent / name
                digest = sha256(path)
                if digest != evaluation['outputs_sha256'][name]:
                    raise ValueError(f'Changed evaluator output: {path}')
                inputs[str(path)] = digest
            identity = dict(representation=pl.lit(declaration['model']), batch=pl.lit(declaration['batch']))
            frames.append(pl.read_parquet(score_path).with_columns(**identity))
            controls.append(pl.read_parquet(score_path.parent / 'controls.parquet').with_columns(**identity))
        reported = pl.read_parquet(directory / 'allele_summary.parquet')
        for condition, (any_rule, cohorts) in CONDITIONS.items():
            summary = hit_cohorts(frames, task, settings, pairs, all_rule=details['all_rule'], any_rule=any_rule,
                                  controls=controls)['allele_summary']
            if any_rule == details.get('any_rule', 'lenient'):
                # The re-derived cohorts must equal the report's own.
                for cohort in cohorts:
                    a = summary.filter(pl.col('cohort') == cohort).sort('representation', 'channel', 'allele')
                    b = reported.filter(pl.col('cohort') == cohort).sort('representation', 'channel', 'allele')
                    if not a.select('representation', 'channel', 'allele', 'hit').equals(
                            b.select('representation', 'channel', 'allele', 'hit')):
                        raise ValueError(f'{protocol}/{task}/{cohort}: re-derived calls differ from the report')
            alleles_all.append(summary.filter(pl.col('cohort').is_in(cohorts)).with_columns(
                condition=pl.lit(f'{protocol}-{condition}'), protocol=pl.lit(protocol), rule=pl.lit(condition),
                task=pl.lit(task)))
        # Coverage (allele sets are shared by every setting within a cohort).
        for cohort in COHORTS:
            ids = reported.filter(pl.col('cohort') == cohort).select('allele').unique()
            joined = ids.join(author, on='allele', how='left')
            coverage.append({'protocol': protocol, 'task': task, 'cohort': cohort, 'n_alleles': ids.height,
                             'n_genes': ids.with_columns(g=pl.col('allele').str.split('_').list.first())['g'].n_unique(),
                             'author_positives': int((joined['label'] == 1).sum()),
                             'author_negatives': int((joined['label'] == 0).sum())})
        # Control validation on paired units (both batches of a pair, all settings).
        units = control_units(controls, task, pairs)
        sample, held = control_validation(units, task, settings, rules=('original', 'sidak'))
        native = control_rates(units, batch_thresholds(units, task, .95).drop('q'), settings)
        strict_in = native.filter(pl.col('scope').is_in(['all', 'pair_all'])).select(
            pl.lit('strict').alias('rule'), 'representation', 'channel', 'pair_name', 'n_units', 'n_hits', 'rate')
        validation.append(pl.concat([sample.select('rule', 'representation', 'channel', 'pair_name', 'n_units', 'n_hits', 'rate'),
                                     strict_in], how='vertical_relaxed').with_columns(protocol=pl.lit(protocol), task=pl.lit(task)))
        logo.append(held.with_columns(protocol=pl.lit(protocol), task=pl.lit(task)))
        # ClinVar (coarse) agreement: pooled and within gene, per condition and cohort.
        clin = pl.read_csv(directory / 'annotation-labels.csv', infer_schema_length=0).filter(
            (pl.col('predictor') == 'clinvar') & pl.col('coarse_label').is_in(['Pathogenic', 'Benign'])).select(
            'allele', (pl.col('coarse_label') == 'Pathogenic').cast(pl.Int64).alias('y'))
        for part in alleles_all:
            if part['task'][0] != task or part['protocol'][0] != protocol:
                continue
            for (condition, cohort), frame in part.group_by('condition', 'cohort', maintain_order=True):
                frame = frame.with_columns(setting=pl.col('representation') + '/' + pl.col('channel'))
                order = [f'{r}/{c}' for r, c in settings]
                hits = frame.pivot(on='setting', index='allele', values='hit').join(clin, on='allele', how='inner').sort('allele')
                scores = frame.pivot(on='setting', index='allele', values='mean_score').join(clin, on='allele', how='inner').sort('allele')
                y = hits['y'].to_numpy()
                h = hits.select(order).to_numpy().astype(float)
                x = scores.select(order).to_numpy().astype(float)
                genes = gb.gene_from_allele(hits['allele'].to_numpy())
                within = gb.within_gene_agreement(y, h, x, genes, n_perm=args.perm, seed=args.seed)
                pooled = gb.weighted_binary(y, h, np.ones((1, len(y))))
                auroc = gb.weighted_auroc(y, x, np.ones((1, len(y))))[0]
                for s, (representation, channel) in enumerate(settings):
                    tp = int(h[y == 1, s].sum()); fp = int(h[y == 0, s].sum())
                    fn, tn = int(y.sum()) - tp, int((1 - y).sum()) - fp
                    clinvar.append({'protocol': protocol, 'task': task, 'condition': condition, 'cohort': cohort,
                                    'representation': representation, 'channel': channel,
                                    'n_pathogenic': int(y.sum()), 'n_benign': int((1 - y).sum()), 'TP': tp, 'FP': fp,
                                    'precision': float(pooled['precision'][0, s]), 'recall': float(pooled['recall'][0, s]),
                                    'F1': float(pooled['F1'][0, s]),
                                    'fisher_p': float(fisher_exact([[tp, fp], [fn, tn]], alternative='greater').pvalue),
                                    'pooled_score_AUROC': float(auroc[s]),
                                    'informative_genes': within['informative_genes'],
                                    'within_MH_OR': float(within['MH_OR'][s]), 'within_TP': float(within['within_TP'][s]),
                                    'within_TP_expected': float(within['within_TP_expected'][s]),
                                    'within_TP_perm_p': float(within['within_TP_perm_p'][s]),
                                    'within_score_AUROC': float(within['stratified_AUROC'][s]),
                                    'within_score_AUROC_perm_p': float(within['stratified_AUROC_perm_p'][s])})
    alleles = pl.concat(alleles_all, how='diagonal_relaxed')
    args.output.mkdir(parents=True)
    hit_rates, ranking, scores, labels_out = [], [], [], []
    for task, settings in settings_by_task.items():
        part = alleles.filter(pl.col('task') == task)
        groups = part.select('condition', 'cohort').unique().rows()
        protocols = sorted(set(part['protocol']))
        comparisons = []
        for cohort in ['any_available', 'complete_pair_any']:
            for a, b in [('v1-lenient', 'v2-sidak'), ('v1-sidak', 'v2-sidak'), ('v1-lenient', 'v1-sidak'),
                         ('v2-lenient', 'v2-sidak'), ('v1-lenient', 'v2-lenient')]:
                if (a, cohort) in groups and (b, cohort) in groups:
                    comparisons.append(((a, cohort), (b, cohort)))
            if ('v2-sidak', cohort) in groups and ('v2-strict', 'complete_pair_all') in groups:
                comparisons.append((('v2-sidak', cohort), ('v2-strict', 'complete_pair_all')))
        if all(f'{p}-strict' in set(part['condition']) for p in ['v1', 'v2']):
            comparisons.append((('v1-strict', 'complete_pair_all'), ('v2-strict', 'complete_pair_all')))
        boot = gene_bootstrap(part.select('condition', 'cohort', 'representation', 'channel', 'allele', 'hit'), settings,
                              n_boot=args.boot, seed=args.seed, comparisons=comparisons)
        hit_rates.append(boot['hit_rates'].with_columns(task=pl.lit(task)))
        ranking.append(boot['ranking'].with_columns(task=pl.lit(task)))
        # Score summary (pooled and gene macro) on the ANY cohorts' mean scores (rule independent).
        for protocol in protocols:
            for cohort in ['any_available', 'complete_pair_any']:
                frame = part.filter((pl.col('protocol') == protocol) & (pl.col('rule') == 'lenient') & (pl.col('cohort') == cohort))
                wide = frame.with_columns(setting=pl.col('representation') + '/' + pl.col('channel')).pivot(
                    on='setting', index='allele', values='mean_score').sort('allele')
                order = [f'{r}/{c}' for r, c in settings]
                values = wide.select(order).to_numpy().astype(float)
                result = gb.balanced_means(values, gb.gene_from_allele(wide['allele'].to_numpy()), ks=(1,), n_draws=10,
                                           n_boot=args.boot, seed=args.seed)
                for weighting in ['pooled', 'gene_macro']:
                    estimate = result[weighting]['estimate']
                    ranks = np.empty(len(order), int)
                    ranks[np.argsort(-estimate, kind='stable')] = np.arange(1, len(order) + 1)
                    for s, (representation, channel) in enumerate(settings):
                        scores.append({'protocol': protocol, 'task': task, 'cohort': cohort, 'weighting': weighting,
                                       'representation': representation, 'channel': channel, 'n_alleles': len(wide),
                                       'mean_score': float(estimate[s]), 'lo': float(result[weighting]['boot_lo'][s]),
                                       'hi': float(result[weighting]['boot_hi'][s]), 'rank': int(ranks[s])})
        labels_out.append(author_label_table(part.select('condition', 'cohort', 'representation', 'channel', 'allele', 'hit'),
                                             author).with_columns(task=pl.lit(task)))
    outputs = {'coverage.csv': pl.DataFrame(coverage),
               'control-validation.csv': pl.concat(validation, how='diagonal_relaxed'),
               'control-logo.csv': pl.concat(logo, how='diagonal_relaxed'),
               'hit-rates.csv': pl.concat(hit_rates), 'ranking.csv': pl.concat(ranking),
               'score-summary.csv': pl.DataFrame(scores), 'clinvar.csv': pl.DataFrame(clinvar),
               'author-labels.csv': pl.concat(labels_out)}
    for name, frame in outputs.items():
        frame.write_csv(args.output / name)
    alleles.write_parquet(args.output / 'calls.parquet')
    save_json(args.output / 'receipt.json', {
        'schema_version': 1, 'status': 'complete', 'reports': args.report, 'label_tier': args.label_tier,
        'parameters': {'gene_bootstrap': args.boot, 'within_gene_permutations': args.perm, 'seed': args.seed},
        'conditions': {k: {'any_rule': v[0], 'cohorts': v[1]} for k, v in CONDITIONS.items()},
        'inputs_sha256': inputs,
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__).resolve(),
                          *sorted((ROOT / 'src/prot_loc_benchmark/benchmark').glob('*.py'))]},
        'outputs_sha256': {p.name: sha256(p) for p in sorted(args.output.iterdir()) if p.is_file()}})
    print(json.dumps({'output': str(args.output), 'rows': {k: v.height for k, v in outputs.items()}}, indent=2))


if __name__ == '__main__':
    main()
