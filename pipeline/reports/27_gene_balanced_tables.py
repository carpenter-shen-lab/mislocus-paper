#!/usr/bin/env python3
"""Reference-protein (gene)-balanced versions of completed hit/clinical reports.

Reads completed ``22_report_clinical.py`` outputs (one per task), re-derives the
calibrated hit cohorts from the score files those reports bound (both ALL
rules), checks them against the reported allele summary, and writes pooled,
gene-macro and variant-balanced (k alleles per gene, repeated draws) summaries
with gene-bootstrap intervals, gene-stratified clinical/predictor agreement and
ranking-stability tables. No score, threshold or hit call is recomputed.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

HIT_COHORTS = {  # output name -> (hit_cohorts cohort, all_rule)
    'ANY_available': ('any_available', 'all_retained_batches'),
    'ANY_complete_pair': ('complete_pair_any', 'all_retained_batches'),
    'ALL_one_complete_pair': ('complete_pair_all', 'any_complete_pair'),
    'ALL_every_retained_batch': ('complete_pair_all', 'all_retained_batches'),
}
SCORE_POPULATIONS = {'any_available': 'ANY_available', 'complete_pair': 'ANY_complete_pair'}
SCORE_METRIC = {'xgb': 'xgb_AUROC_mean', 'pa': 'pa_mAP_norm_mean'}
CLINICAL_COHORTS = ['ANY_complete_pair', 'ALL_one_complete_pair', 'ALL_every_retained_batch']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', nargs=2, action='append', required=True, metavar=('TASK', 'DIRECTORY'),
                        help='Completed 22_report_clinical.py output for xgb or pa')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ks', type=int, nargs='+', default=[1, 3, 5])
    parser.add_argument('--draws', type=int, default=1000)
    parser.add_argument('--boot', type=int, default=2000)
    parser.add_argument('--perm', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--top', type=int, default=10)
    parser.add_argument('--extra-hits', nargs=2, action='append', default=[], metavar=('TASK', 'FILE'),
                        help='Optional alternative per-allele hit calls (e.g. recalibrated rules) with columns '
                             'condition,cohort,representation,channel,allele,hit (optional target_rule); re-weighted as extra hit-rate tables')
    parser.add_argument('--provenance', type=Path, action='append', default=[],
                        help='Extra files whose hashes are recorded (e.g. the baseline manifest)')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    for name in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'NUMBA_NUM_THREADS']:
        os.environ.setdefault(name, '1')
    import numpy as np
    import polars as pl
    from prot_loc_benchmark.benchmark import gene_balanced as gb
    from prot_loc_benchmark.benchmark.hits import hit_cohorts
    from prot_loc_benchmark.workflows.features import sha256, save_json

    sources = [ROOT / 'src/prot_loc_benchmark/benchmark/gene_balanced.py', ROOT / 'src/prot_loc_benchmark/benchmark/hits.py',
               Path(__file__).resolve()]
    source_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in sources}
    inputs = {str(p.resolve()): sha256(p) for p in args.provenance}
    imbalance, gene_counts, means, ranking, clinical, within, checks = [], [], [], [], [], [], []
    any_rules = {}

    def rank_rows(key: dict, settings, results: dict, metric_field='estimate'):
        reference = results['pooled'][metric_field]
        names = [f'{r}/{c}' for r, c in settings]
        for weighting, result in results.items():
            row = key | {'weighting': weighting, 'top1_setting': names[int(np.nanargmax(result[metric_field]))]}
            row |= gb.ranking_agreement(reference, result[metric_field])
            sample = result.get('draws', result.get('boots'))
            kind = 'variant_draws_vs_pooled' if 'draws' in result else 'gene_bootstrap_vs_own_estimate'
            own = reference if 'draws' in result else result[metric_field]
            row |= {'resample_kind': kind} | {f'resample_{k}': v for k, v in gb.draw_rank_stability(own, sample).items()}
            ranking.append(row)

    for task, directory in args.report:
        directory = Path(directory)
        receipt_path = directory / 'report.json'
        receipt = json.loads(receipt_path.read_text())
        details = receipt['details']
        if receipt.get('status') != 'complete' or details['task'] != task:
            raise ValueError(f'{directory}: not a completed {task} report')
        inputs[str(receipt_path.resolve())] = sha256(receipt_path)
        for name in ['allele_summary.parquet', 'annotation-labels.csv', 'binary-statistics.csv', 'continuous-statistics.csv']:
            if sha256(directory / name) != receipt['outputs_sha256'][name]:
                raise ValueError(f'Changed report output: {directory / name}')
            inputs[str((directory / name).resolve())] = receipt['outputs_sha256'][name]
        frames, controls = [], []
        any_rule = details.get('any_rule', 'lenient')
        any_rules[task] = any_rule
        for declaration in receipt['input_declarations']:
            path = Path(declaration['file'])
            digest = sha256(path)
            if digest != receipt['inputs_sha256'][str(path)]:
                raise ValueError(f'Score file changed since reporting: {path}')
            inputs[str(path)] = digest
            frame = pl.read_parquet(path) if path.suffix == '.parquet' else pl.read_csv(path)
            frames.append(frame.with_columns(representation=pl.lit(declaration['model']), batch=pl.lit(declaration['batch'])))
            if any_rule != 'lenient':
                # Protocol v2: the Sidak ANY rule needs the controls the report bound.
                control_path = Path(declaration['controls'])
                digest = sha256(control_path)
                if digest != receipt['inputs_sha256'][str(control_path)]:
                    raise ValueError(f'Control file changed since reporting: {control_path}')
                inputs[str(control_path)] = digest
                controls.append(pl.read_parquet(control_path).with_columns(
                    representation=pl.lit(declaration['model']), batch=pl.lit(declaration['batch'])))
        settings = [tuple(s) for s in details['settings']]
        pairs = {k: tuple(v) for k, v in details['biorep_pairs'].items()}
        summaries = {rule: hit_cohorts(frames, task, settings, pairs, all_rule=rule, any_rule=any_rule,
                                       controls=controls or None)['allele_summary']
                     for rule in ['any_complete_pair', 'all_retained_batches']}
        reported = pl.read_parquet(directory / 'allele_summary.parquet').sort('cohort', 'representation', 'channel', 'allele')
        again = summaries[details['all_rule']].sort('cohort', 'representation', 'channel', 'allele')
        same = (reported.select('cohort', 'representation', 'channel', 'allele', 'hit', 'n_batches').equals(
            again.select('cohort', 'representation', 'channel', 'allele', 'hit', 'n_batches'))
            and np.allclose(reported['mean_score'], again['mean_score'], rtol=0, atol=1e-12))
        if not same:
            raise ValueError(f'{task}: re-derived hit cohorts differ from the reported allele summary')
        checks.append({'task': task, 'check': 'rederived allele summary equals report', 'all_rule': details['all_rule'], 'passed': True})
        rules = [summaries[r].filter(pl.col('cohort') == 'complete_pair_all').select('representation', 'channel', 'allele', 'hit', 'n_batches')
                 for r in ['any_complete_pair', 'all_retained_batches']]
        joined = rules[0].join(rules[1], on=['representation', 'channel', 'allele'], how='full', validate='1:1')
        checks.append({'task': task, 'check': 'ALL-rule comparison',
                       'alleles_with_two_or_more_complete_pairs': joined.filter(pl.col('n_batches') > 2)['allele'].n_unique(),
                       'allele_setting_calls_differing': joined.filter(pl.col('hit') != pl.col('hit_right')).height,
                       'allele_setting_calls': joined.height, 'passed': True})
        for cohort in ['any_available', 'complete_pair_any']:
            a, b = (summaries[r].filter(pl.col('cohort') == cohort).sort('representation', 'channel', 'allele')
                    for r in summaries)
            if not (a.drop('mean_score').equals(b.drop('mean_score'))
                    and np.allclose(a['mean_score'], b['mean_score'], rtol=0, atol=1e-12)):
                raise ValueError('ANY cohorts must not depend on the ALL rule')

        def wide(cohort_name, column):
            cohort, rule = HIT_COHORTS[cohort_name]
            part = summaries[rule].filter(pl.col('cohort') == cohort).with_columns(
                setting=pl.col('representation') + '/' + pl.col('channel'))
            table = part.pivot(on='setting', index='allele', values=column).sort('allele')
            order = [f'{r}/{c}' for r, c in settings]
            if set(table.columns) != {'allele', *order} or table.select(order).null_count().sum_horizontal().item():
                raise ValueError(f'{task}/{cohort_name}: alleles are not shared by every setting')
            return table['allele'].to_numpy(), table.select(order).to_numpy().astype(float)

        # 1. Imbalance of variant-reference pairs (alleles) across reference proteins.
        for population, cohort_name in SCORE_POPULATIONS.items():
            alleles, _ = wide(cohort_name, 'mean_score')
            genes = gb.gene_from_allele(alleles)
            imbalance.append({'task': task, 'population': population} | gb.imbalance_summary(genes, top=args.top))
            names, _, counts = gb.gene_codes(genes)
            gene_counts += [{'task': task, 'population': population, 'gene': g, 'n_alleles': int(n)} for g, n in zip(names, counts)]

        # 2. Pooled / gene-macro / variant-balanced means: scores and hit rates.
        jobs = [(SCORE_METRIC[task], population, cohort_name, 'mean_score') for population, cohort_name in SCORE_POPULATIONS.items()]
        jobs += [('hit_rate', cohort_name, cohort_name, 'hit') for cohort_name in HIT_COHORTS]
        for metric, population, cohort_name, column in jobs:
            alleles, values = wide(cohort_name, column)
            genes = gb.gene_from_allele(alleles)
            results = gb.balanced_means(values, genes, ks=args.ks, n_draws=args.draws, n_boot=args.boot, seed=args.seed)
            for weighting, result in results.items():
                order = np.argsort(-result['estimate'], kind='stable')
                ranks = np.empty(len(order), int)
                ranks[order] = np.arange(1, len(order) + 1)
                for s, (representation, channel) in enumerate(settings):
                    means.append({'task': task, 'metric': metric, 'population': population, 'representation': representation,
                                  'channel': channel, 'weighting': weighting, 'estimate': result['estimate'][s],
                                  'draw_mean': result.get('draw_mean', [None] * len(settings))[s],
                                  'draw_lo': result.get('draw_lo', [None] * len(settings))[s],
                                  'draw_hi': result.get('draw_hi', [None] * len(settings))[s],
                                  'gene_boot_lo': result['boot_lo'][s], 'gene_boot_hi': result['boot_hi'][s],
                                  'rank': int(ranks[s]), 'n_alleles': len(alleles), 'n_genes': len(set(genes))})
            rank_rows({'task': task, 'metric': metric, 'population': population, 'predictor': None, 'tier': None}, settings, results)

        # 3. Clinical/predictor agreement with gene weighting and within-gene tests.
        labels = pl.read_csv(directory / 'annotation-labels.csv', infer_schema_length=0)
        binary_ref = pl.read_csv(directory / 'binary-statistics.csv', infer_schema_length=0)
        continuous_ref = pl.read_csv(directory / 'continuous-statistics.csv', infer_schema_length=0)
        _, score_values = wide('ANY_complete_pair', 'mean_score')
        for predictor in details['predictors']:
            for tier in (['coarse'] if predictor == 'esm1b' else ['coarse', 'strict']):
                tier_labels = dict(labels.filter(pl.col('predictor') == predictor).select('allele', tier + '_label').iter_rows())
                for cohort_name in CLINICAL_COHORTS:
                    alleles, hits = wide(cohort_name, 'hit')
                    score_alleles, _ = wide('ANY_complete_pair', 'mean_score')
                    if not (alleles == score_alleles).all():
                        raise ValueError('Complete-pair cohorts must share alleles')
                    label = np.array([tier_labels.get(a) for a in alleles], dtype=object)
                    keep = np.isin(label, ['Pathogenic', 'Benign'])
                    y = (label[keep] == 'Pathogenic').astype(int)
                    genes = gb.gene_from_allele(alleles[keep])
                    key = {'task': task, 'predictor': predictor, 'tier': tier, 'cohort': cohort_name,
                           'n_labelled': int(keep.sum()), 'n_pathogenic': int(y.sum()), 'n_benign': int((1 - y).sum()),
                           'n_genes': len(set(genes))}
                    if y.sum() < 2 or (1 - y).sum() < 2:
                        within.append(key | {'estimable': False})
                        continue
                    agreement = gb.balanced_agreement(y, hits[keep], score_values[keep], genes, ks=args.ks,
                                                      n_draws=args.draws, n_boot=args.boot, seed=args.seed)
                    tests = gb.pooled_tests(y, hits[keep], score_values[keep])
                    stratified = gb.within_gene_agreement(y, hits[keep], score_values[keep], genes, n_perm=args.perm, seed=args.seed)
                    for s, (representation, channel) in enumerate(settings):
                        for weighting, metrics in agreement.items():
                            for metric, value in metrics.items():
                                clinical.append(key | {'representation': representation, 'channel': channel, 'weighting': weighting,
                                                       'metric': metric, 'estimate': value['estimate'][s],
                                                       'lo': value['lo'][s], 'hi': value['hi'][s],
                                                       'interval': 'variant_draw_2.5-97.5' if 'draws' in value else 'gene_bootstrap_95'})
                        row = key | {'representation': representation, 'channel': channel, 'estimable': True,
                                     'pooled_F1': agreement['pooled']['F1']['estimate'][s],
                                     'gene_weighted_F1': agreement['gene_weighted']['F1']['estimate'][s],
                                     'pooled_AUROC': agreement['pooled']['AUROC']['estimate'][s],
                                     'gene_weighted_AUROC': agreement['gene_weighted']['AUROC']['estimate'][s],
                                     'pooled_fisher_p': tests['fisher_p'][s], 'pooled_MWU_p': tests['MWU_p'][s]}
                        row |= {k: (v[s] if isinstance(v, np.ndarray) else v) for k, v in stratified.items()}
                        within.append(row)
                    # The pooled weighting must reproduce the reported statistics exactly.
                    report_all = 'ALL_every_retained_batch' if details['all_rule'] == 'all_retained_batches' else 'ALL_one_complete_pair'
                    report_cohort = {'ANY_complete_pair': 'complete_pair_any', report_all: 'complete_pair_all'}
                    for s, (representation, channel) in enumerate(settings):
                        row = within[len(within) - len(settings) + s]
                        if tier == 'coarse' and cohort_name in report_cohort:
                            ref = binary_ref.filter((pl.col('predictor') == predictor) & (pl.col('cohort') == report_cohort[cohort_name])
                                                    & (pl.col('representation') == representation) & (pl.col('channel') == channel)).row(0, named=True)
                            for metric in ['precision', 'recall', 'F1']:
                                expected = float(ref[metric]) if ref[metric] not in ('', None) else np.nan
                                got = agreement['pooled'][metric]['estimate'][s]
                                if not (np.isclose(got, expected, atol=1e-12) or (np.isnan(got) and np.isnan(expected))):
                                    raise ValueError(f'Pooled {metric} disagrees with report for {task}/{predictor}/{representation}/{channel}')
                            if not np.isclose(tests['fisher_p'][s], float(ref['fisher_p']), rtol=1e-9):
                                raise ValueError('Pooled Fisher p disagrees with report')
                            row['reported_fisher_q'] = float(ref['fisher_q']) if ref['fisher_q'] not in ('', None) else None
                        if cohort_name == 'ANY_complete_pair':
                            ref = continuous_ref.filter((pl.col('predictor') == predictor) & (pl.col('tier') == tier)
                                                        & (pl.col('representation') == representation) & (pl.col('channel') == channel)).row(0, named=True)
                            if not np.isclose(agreement['pooled']['AUROC']['estimate'][s], (float(ref['rank_biserial_P_minus_B']) + 1) / 2, atol=1e-12) \
                                    or not np.isclose(tests['MWU_p'][s], float(ref['MWU_p']), rtol=1e-9):
                                raise ValueError('Pooled AUROC/MWU disagrees with report')
                            row['reported_MWU_q'] = float(ref['MWU_q']) if ref['MWU_q'] not in ('', None) else None
                    for metric in ['F1', 'AUROC', 'precision', 'recall']:
                        rank_rows({'task': task, 'metric': f'clinical_{metric}', 'population': cohort_name,
                                   'predictor': predictor, 'tier': tier},
                                  settings, {w: {'estimate': m[metric]['estimate'], **({'draws': m[metric]['draws']} if 'draws' in m[metric] else {'boots': m[metric]['boots']})}
                                             for w, m in agreement.items()})
        checks.append({'task': task, 'check': 'pooled clinical weighting reproduces reported precision/recall/F1/Fisher/AUROC/MWU', 'passed': True})

    extra = []
    for task, name in args.extra_hits:
        path = Path(name).resolve()
        inputs[str(path)] = sha256(path)
        calls = pl.read_parquet(path)
        if 'target_rule' not in calls.columns:
            calls = calls.with_columns(target_rule=pl.lit('none'))
        required = {'condition', 'target_rule', 'cohort', 'representation', 'channel', 'allele', 'hit'}
        if not required <= set(calls.columns) or calls['hit'].dtype != pl.Boolean or calls['hit'].null_count():
            raise ValueError(f'{path}: extra hit calls need {sorted(required)} with boolean hits')
        if 'task' in calls.columns and set(calls['task']) != {task}:
            raise ValueError(f'{path}: task column disagrees with {task}')
        calls = calls.with_columns(setting=pl.col('representation') + '/' + pl.col('channel'))
        for (condition, target_rule, cohort), part in calls.group_by(['condition', 'target_rule', 'cohort'], maintain_order=True):
            settings = [tuple(s.split('/')) for s in dict.fromkeys(part.sort('representation', 'channel')['setting'])]
            table = part.pivot(on='setting', index='allele', values='hit').sort('allele')
            order = [f'{r}/{c}' for r, c in settings]
            if table.select(order).null_count().sum_horizontal().item():
                raise ValueError(f'{path}: {condition}/{target_rule}/{cohort} alleles are not shared by every setting')
            alleles, values = table['allele'].to_numpy(), table.select(order).to_numpy().astype(float)
            genes = gb.gene_from_allele(alleles)
            results = gb.balanced_means(values, genes, ks=args.ks, n_draws=args.draws, n_boot=args.boot, seed=args.seed)
            for weighting, result in results.items():
                ranks = np.empty(len(order), int)
                ranks[np.argsort(-result['estimate'], kind='stable')] = np.arange(1, len(order) + 1)
                for s, (representation, channel) in enumerate(settings):
                    extra.append({'task': task, 'source': str(path), 'condition': condition, 'target_rule': target_rule,
                                  'cohort': cohort, 'representation': representation, 'channel': channel, 'weighting': weighting,
                                  'estimate': result['estimate'][s], 'gene_boot_lo': result['boot_lo'][s],
                                  'gene_boot_hi': result['boot_hi'][s], 'rank': int(ranks[s]),
                                  'n_alleles': len(alleles), 'n_genes': len(set(genes))})
            rank_rows({'task': task, 'metric': f'extra_hit_rate:{condition}/{target_rule}', 'population': cohort,
                       'predictor': None, 'tier': None}, settings, results)

    within_frame = pl.DataFrame(within, infer_schema_length=None)
    if 'stratified_AUROC_perm_p' in within_frame.columns:
        families = []
        for _, part in within_frame.with_row_index().filter(pl.col('estimable')).group_by(['task', 'predictor', 'tier', 'cohort']):
            families.append(part.select('index').with_columns(
                stratified_AUROC_perm_q=pl.Series(gb.benjamini_hochberg(part['stratified_AUROC_perm_p'].to_numpy())),
                within_TP_perm_q=pl.Series(gb.benjamini_hochberg(part['within_TP_perm_p'].to_numpy()))))
        within_frame = within_frame.with_row_index().join(pl.concat(families), on='index', how='left').drop('index')
    args.output.mkdir(parents=True)
    outputs = {'imbalance-summary.csv': pl.DataFrame(imbalance), 'alleles-per-gene.csv': pl.DataFrame(gene_counts),
               'balanced-metrics.csv': pl.DataFrame(means, infer_schema_length=None),
               'clinical-balanced.csv': pl.DataFrame(clinical, infer_schema_length=None),
               'clinical-within-gene.csv': within_frame,
               'ranking-stability.csv': pl.DataFrame(ranking, infer_schema_length=None)}
    if extra:
        outputs['extra-hits-balanced.csv'] = pl.DataFrame(extra, infer_schema_length=None)
    for name, frame in outputs.items():
        frame.write_csv(args.output / name)  # full precision: small p-values must survive
    if source_hashes != {str(p.relative_to(ROOT)): sha256(p) for p in sources}:
        raise ValueError('Sources changed during the run')
    if any(sha256(Path(p)) != d for p, d in inputs.items()):
        raise ValueError('Inputs changed during the run')
    try:
        commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain', '--', 'src', 'scripts'], capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    save_json(args.output / 'receipt.json', {
        'schema_version': 1, 'status': 'complete', 'git_head': commit, 'worktree_dirty_src_or_scripts': dirty,
        'parameters': {'ks': args.ks, 'draws': args.draws, 'gene_bootstrap': args.boot, 'within_gene_permutations': args.perm,
                       'seed': args.seed, 'top': args.top},
        'policy': {'gene': 'text before the first underscore of the allele identity (checked against XGB gene and inventory symbol)',
                   'pooled': 'each allele weight 1 (reported summary)', 'gene_macro': 'mean within gene then across genes',
                   'balanced_k': 'up to k alleles per gene without replacement per draw; estimate column is the exact expectation for means and the draw mean for ratio metrics',
                   'gene_weighted_clinical': 'each gene total weight 1 over its labelled P/B alleles',
                   'intervals': 'gene bootstrap (whole genes with replacement) percentiles; balanced draws give variant-selection percentiles',
                   'within_gene': 'P/B labels permuted within gene; stratified AUROC two-sided, within-gene TP one-sided greater; BH across settings per task/predictor/tier/cohort',
                   'hit_cohorts': HIT_COHORTS, 'any_rule': any_rules, 'checks': checks},
        'inputs_sha256': inputs, 'source_sha256': source_hashes,
        'runtime': {name: importlib.metadata.version(name) for name in ['polars', 'numpy', 'scipy']},
        'outputs_sha256': {p.name: sha256(p) for p in sorted(args.output.iterdir()) if p.is_file()}})
    print(json.dumps({'output': str(args.output), 'rows': {k: v.height for k, v in outputs.items()}}, indent=2))


if __name__ == '__main__':
    main()
