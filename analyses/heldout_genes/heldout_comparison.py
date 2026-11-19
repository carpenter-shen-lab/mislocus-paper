#!/usr/bin/env python3
"""Issue #3: held-out vs seen genes, fine-tuned vs held-out vs frozen, under protocol T4 v2.

Every setting is read from completed v2 score directories (scores/<task>/<rep>/EMBED/<batch>/
{scores,controls}.parquet) and relabelled to a short name. Hits use benchmark.hits.hit_cohorts
with any_rule='sidak' and all_rule from settings-v2, over ONE call per task containing all
compared settings, so every setting is evaluated on the same shared alleles and batches.

Pre-registered primary endpoints (issue #3 plan): on held-out genes, complete-pair XGB
median AUROC and v2 Sidak hit rate (complete_pair_any). Statistics:
- paired per-allele delta (score), gene-cluster bootstrap 95% CI (resample genes),
  Wilcoxon signed-rank on gene-mean deltas;
- hit rate: exact McNemar on discordant alleles, gene bootstrap CI of the rate difference;
- difference in differences (held-out delta minus seen delta), bootstrap stratified by gene set;
- ClinVar AUROC (P/LP vs B/LB, coarse) and L0_author positives: descriptive.
Options added for the MAE / Cytoself / 2-channel tracks (they leave every earlier number unchanged):
- --all-genes: also an 'all' gene set (per-setting values and paired comparisons), with its own RNG;
- --label-metrics: L0_author recall/precision/F1/AUROC/AP with gene-clustered CIs on held-out genes
  (31's label_metrics_table on the shared allele summary restricted to held-out-gene alleles).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from prot_loc_benchmark.benchmark.hits import hit_cohorts  # noqa: E402
from prot_loc_benchmark.workflows.clinical import annotation_labels  # noqa: E402
from prot_loc_benchmark.benchmark.label_metrics import label_metrics_table  # noqa: E402

SCORE = {'xgb': 'auroc_mean', 'pa': 'mAP_vs_ref_norm'}
N_BOOT, SEED = 2000, 0


def load(root: Path, task: str, rep: str, label: str):
    """rep may be 'name' (channel EMBED) or 'name:channel' (e.g. cytoself:combined).

    The source channel only selects the directory; every setting is relabelled to
    channel 'EMBED' so settings with different native channel names share one call.
    """
    rep, _, channel = rep.partition(':')
    scores, controls = [], []
    for batch_dir in sorted((root / task / rep / (channel or 'EMBED')).iterdir()):
        if not batch_dir.is_dir() or '.incomplete' in batch_dir.name:
            continue
        if not (batch_dir / 'evaluation.json').exists():
            raise ValueError(f'Incomplete evaluation: {batch_dir}')
        for name, sink in (('scores', scores), ('controls', controls)):
            frame = pl.read_parquet(batch_dir / f'{name}.parquet')
            sink.append(frame.with_columns(representation=pl.lit(label), channel=pl.lit('EMBED'),
                                           batch=pl.lit(batch_dir.name)))
    if len(scores) != 6:
        raise ValueError(f'{label} {task}: expected 6 batches, found {len(scores)}')
    return scores, controls


def gene_boot_ci(values_by_gene: dict[str, np.ndarray], fn, rng, n=N_BOOT):
    genes = list(values_by_gene)
    draws = []
    for _ in range(n):
        pick = rng.integers(0, len(genes), len(genes))
        draws.append(fn(np.concatenate([values_by_gene[genes[i]] for i in pick])))
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def paired(table: pl.DataFrame, a: str, b: str, rng) -> dict:
    """table: allele, gene, score_<setting>, hit_<setting>; delta = a - b."""
    t = table.drop_nulls([f'score_{a}', f'score_{b}'])
    delta = (t[f'score_{a}'] - t[f'score_{b}']).to_numpy()
    genes = t['gene'].to_numpy()
    by_gene = {g: delta[genes == g] for g in np.unique(genes)}
    gene_means = np.array([v.mean() for v in by_gene.values()])
    ha, hb = t[f'hit_{a}'].to_numpy().astype(bool), t[f'hit_{b}'].to_numpy().astype(bool)
    pairs = np.stack([ha, hb], 1).astype(float)
    pairs_by_gene = {g: pairs[genes == g] for g in by_gene}
    only_a, only_b = int((ha & ~hb).sum()), int((~ha & hb).sum())
    med_a, med_b = float(np.median(t[f'score_{a}'])), float(np.median(t[f'score_{b}']))
    scores_by_gene = {g: np.stack([t[f'score_{a}'].to_numpy()[genes == g], t[f'score_{b}'].to_numpy()[genes == g]], 1)
                      for g in by_gene}
    return {
        'n_alleles': len(t), 'n_genes': len(by_gene),
        'median_a': med_a, 'median_b': med_b, 'median_difference': med_a - med_b,
        'median_difference_ci': gene_boot_ci(scores_by_gene, lambda x: np.median(x[:, 0]) - np.median(x[:, 1]), rng),
        'mean_delta': float(delta.mean()), 'mean_delta_ci': gene_boot_ci(by_gene, np.mean, rng),
        'median_delta': float(np.median(delta)),
        'wilcoxon_gene_mean_delta_p': float(stats.wilcoxon(gene_means).pvalue) if len(gene_means) > 1 and np.any(gene_means) else float('nan'),
        'hit_rate_a': float(ha.mean()), 'hit_rate_b': float(hb.mean()), 'hit_rate_difference': float(ha.mean() - hb.mean()),
        'hit_rate_difference_ci': gene_boot_ci(pairs_by_gene, lambda x: x[:, 0].mean() - x[:, 1].mean(), rng),
        'mcnemar_only_a': only_a, 'mcnemar_only_b': only_b,
        'mcnemar_exact_p': float(stats.binomtest(only_a, only_a + only_b).pvalue) if only_a + only_b else 1.0,
    }


def did(table: pl.DataFrame, a: str, b: str, rng) -> dict:
    """(mean/median delta on held-out genes) - (same on seen genes), gene bootstrap within each set."""
    out = {}
    parts = {}
    for held in (True, False):
        t = table.filter(pl.col('held_out') == held).drop_nulls([f'score_{a}', f'score_{b}'])
        g = t['gene'].to_numpy()
        x = np.stack([t[f'score_{a}'].to_numpy(), t[f'score_{b}'].to_numpy(),
                      t[f'hit_{a}'].to_numpy().astype(float), t[f'hit_{b}'].to_numpy().astype(float)], 1)
        parts[held] = {k: x[g == k] for k in np.unique(g)}

    def stat(xh, xs):
        return {'mean_delta': (xh[:, 0] - xh[:, 1]).mean() - (xs[:, 0] - xs[:, 1]).mean(),
                'median_difference': (np.median(xh[:, 0]) - np.median(xh[:, 1])) - (np.median(xs[:, 0]) - np.median(xs[:, 1])),
                'hit_rate_difference': (xh[:, 2].mean() - xh[:, 3].mean()) - (xs[:, 2].mean() - xs[:, 3].mean())}
    point = stat(np.concatenate(list(parts[True].values())), np.concatenate(list(parts[False].values())))
    draws = {k: [] for k in point}
    keys = {h: list(parts[h]) for h in parts}
    for _ in range(N_BOOT):
        xs = {h: np.concatenate([parts[h][keys[h][i]] for i in rng.integers(0, len(keys[h]), len(keys[h]))]) for h in parts}
        for k, v in stat(xs[True], xs[False]).items():
            draws[k].append(v)
    for k, v in point.items():
        out[k] = float(v)
        out[k + '_ci'] = [float(np.percentile(draws[k], 2.5)), float(np.percentile(draws[k], 97.5))]
    return out


def clinvar_auroc(table: pl.DataFrame, labels: pl.DataFrame, setting: str) -> dict:
    t = table.join(labels, on='allele', how='inner').filter(pl.col('coarse_label').is_in(['Pathogenic', 'Benign']))
    t = t.drop_nulls(f'score_{setting}')
    y = (t['coarse_label'] == 'Pathogenic').to_numpy()
    if y.all() or not y.any():
        return {'n_P': int(y.sum()), 'n_B': int((~y).sum()), 'auroc': float('nan')}
    u = stats.mannwhitneyu(t[f'score_{setting}'].to_numpy()[y], t[f'score_{setting}'].to_numpy()[~y]).statistic
    return {'n_P': int(y.sum()), 'n_B': int((~y).sum()), 'auroc': float(u / (y.sum() * (~y).sum()))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--setting', nargs=4, action='append', required=True, metavar=('LABEL', 'TASK', 'SCORES_ROOT', 'REP'),
                    help='e.g. holdout xgb runs/issue-3/scoring/x/scores subcell_holdout_v1_vit; repeat per task')
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--labels', type=Path, required=True, help='issue-5 localization_labels.csv')
    ap.add_argument('--annotations', type=Path, required=True, help='metadata/allele_inventory.parquet')
    ap.add_argument('--settings-v2', type=Path, default=ROOT / 'configs/analysis/settings-v2.json')
    ap.add_argument('--comparisons', nargs='+', default=['holdout:s42', 'holdout:frozen4ch', 's42:frozen4ch',
                                                          'holdout:frozen3ch', 's42:frozen3ch'])
    ap.add_argument('--seed-band', nargs='*', default=['s42', 's43', 's44'])
    ap.add_argument('--extra-seed-band', nargs='*', default=[], metavar='NAME=a,b,c',
                    help='additional named seed bands, e.g. holdout=holdout,holdout_s42,holdout_s44')
    ap.add_argument('--all-genes', action='store_true', help="also report an 'all' gene set")
    ap.add_argument('--label-metrics', action='store_true', help='L0_author label metrics on held-out genes')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    v2 = json.loads(a.settings_v2.read_text())
    if v2['any_rule'] != 'sidak':
        raise ValueError('Expected protocol v2 settings')
    split = json.loads(a.split.read_text())
    held = set(split['split']['held_out_genes'])
    lacoste = pl.read_csv(a.labels).filter(pl.col('L0_author') == 1)['allele'].to_list()
    clin, _ = annotation_labels(a.annotations, ['clinvar'])
    clin = clin.select('allele', 'coarse_label')
    a.output.mkdir(parents=True, exist_ok=True)
    report = {'split_sha256': split['split_sha256'], 'held_out_genes': sorted(held), 'any_rule': 'sidak',
              'all_rule': v2['all_rule'], 'n_boot': N_BOOT, 'seed': SEED, 'tasks': {}}
    for task in ('xgb', 'pa'):
        chosen = [(lab, Path(root), rep) for lab, t, root, rep in a.setting if t == task]
        if not chosen:
            continue
        scores, controls = [], []
        for lab, root, rep in chosen:
            s, c = load(root, task, rep, lab)
            scores += s
            controls += c
        labels = [lab for lab, _, _ in chosen]
        cohorts = hit_cohorts(scores, task, [(lab, 'EMBED') for lab in labels], all_rule=v2['all_rule'],
                              any_rule='sidak', controls=controls)
        summary = cohorts['allele_summary']
        summary.write_parquet(a.output / f'{task}-allele-summary.parquet')
        if a.label_metrics:
            sp = summary.with_columns(gene=pl.col('allele').str.split('_').list.first())
            sp = sp.filter(pl.col('gene').is_in(list(held))).drop('gene').to_pandas()
            lm = label_metrics_table(sp, pl.read_csv(a.labels).to_pandas(), ['L0_author'], task, n_boot=N_BOOT, n_perm=2000, seed=SEED)
            lm.to_csv(a.output / f'{task}-label-metrics-heldout.csv', index=False)
        task_report = {'settings': {lab: {'root': str(root), 'representation': rep} for lab, root, rep in chosen}}
        for cohort in ('complete_pair_any', 'any_available'):
            part = summary.filter(pl.col('cohort') == cohort)
            wide = part.pivot(on='representation', index='allele', values=['mean_score', 'hit'])
            wide = wide.rename({c: c.replace('mean_score_', 'score_') for c in wide.columns})
            wide = wide.with_columns(gene=pl.col('allele').str.split('_').list.first()).with_columns(
                held_out=pl.col('gene').is_in(list(held)))
            wide.write_parquet(a.output / f'{task}-{cohort}-wide.parquet')
            rng = np.random.default_rng(SEED)
            block = {}
            subsets = [('held_out', wide.filter(pl.col('held_out'))), ('seen', wide.filter(~pl.col('held_out')))]
            if a.all_genes:
                subsets.append(('all', wide))
            for subset, frame in subsets:
                if subset == 'all':
                    rng_main, rng = rng, np.random.default_rng(SEED + 1)  # keeps the held_out/seen/DiD draws unchanged
                sub = {'n_alleles': frame.height, 'n_genes': frame['gene'].n_unique(),
                       'per_setting': {lab: {'median': float(frame[f'score_{lab}'].median()),
                                             'mean': float(frame[f'score_{lab}'].mean()),
                                             'hit_rate': float(frame[f'hit_{lab}'].mean()),
                                             'median_ci': gene_boot_ci({g: frame.filter(pl.col('gene') == g)[f'score_{lab}'].to_numpy()
                                                                        for g in frame['gene'].unique().sort()}, np.median, rng),
                                             'clinvar': clinvar_auroc(frame, clin, lab)} for lab in labels},
                       'comparisons': {}}
                for comp in a.comparisons:
                    x, y = comp.split(':')
                    if x in labels and y in labels:
                        sub['comparisons'][comp] = paired(frame, x, y, rng)
                def band_summary(members):
                    med = [sub['per_setting'][lab]['median'] for lab in members]
                    hit = [sub['per_setting'][lab]['hit_rate'] for lab in members]
                    return {'seeds': members, 'median_range': [min(med), max(med)], 'median_spread': max(med) - min(med),
                            'hit_rate_range': [min(hit), max(hit)], 'hit_rate_spread': max(hit) - min(hit)}
                band = [lab for lab in a.seed_band if lab in labels]
                if len(band) > 1:
                    sub['seed_band'] = band_summary(band)
                for spec in a.extra_seed_band:
                    name, _, members = spec.partition('=')
                    members = [lab for lab in members.split(',') if lab in labels]
                    if len(members) > 1:
                        sub.setdefault('seed_bands', {})[name] = band_summary(members)
                if subset == 'held_out':
                    pos = frame.filter(pl.col('allele').is_in(lacoste))
                    sub['L0_author_positives'] = {'in_cohort': pos['allele'].to_list(),
                                                  'called': {lab: pos.filter(pl.col(f'hit_{lab}'))['allele'].to_list() for lab in labels}}
                block[subset] = sub
                if subset == 'all':
                    rng = rng_main
            block['difference_in_differences'] = {comp: did(wide, *comp.split(':'), rng) for comp in a.comparisons
                                                  if set(comp.split(':')) <= set(labels)}
            if {'holdout', 's42', 'frozen4ch'} <= set(labels):
                frac = {}
                for subset in ('held_out', 'seen'):
                    p = block[subset]['per_setting']
                    for metric in ('median', 'hit_rate'):
                        gap = p['s42'][metric] - p['frozen4ch'][metric]
                        frac[f'{subset}_{metric}'] = (p['holdout'][metric] - p['frozen4ch'][metric]) / gap if gap else float('nan')
                block['fraction_of_finetuned_advantage_over_frozen4ch_retained'] = frac
            task_report[cohort] = block
        report['tasks'][task] = task_report
    (a.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=True) + '\n')
    print(json.dumps({t: {c: {s: r[c][s]['per_setting'] for s in ('held_out', 'seen')} for c in ('complete_pair_any',)}
                      for t, r in report['tasks'].items()}, indent=1, default=str)[:4000])


if __name__ == '__main__':
    main()
