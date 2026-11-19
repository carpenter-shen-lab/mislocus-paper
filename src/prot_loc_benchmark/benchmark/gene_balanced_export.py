"""Main-result tables with gene-balanced primary estimates and pooled values alongside.

Inputs are the CSV outputs of ``pipeline/reports/27_gene_balanced_tables.py``. The primary
estimate is the gene macro-average (equal to the k=1 variant-balanced
expectation) with a gene-bootstrap 95% CI; pooled values sit next to it. For
clinical/predictor agreement the primary statistic is the within-gene one
(labels permuted within gene), with gene-weighted and pooled values beside it.
"""
from __future__ import annotations

import polars as pl

SETTING = ['representation', 'channel']
PRIMARY = 'gene_macro'

# rule id -> (source, population/cohort key, condition, label)
HIT_RULES = {
    'original_any_available': ('balanced', 'ANY_available', None, 'ANY batch, all shared alleles (original p95 rule)'),
    'original_any_complete_pair': ('balanced', 'ANY_complete_pair', None, 'ANY batch, complete pairs (original p95 rule)'),
    'original_all_strict': ('balanced', 'ALL_every_retained_batch', None,
                            'ALL retained batches, complete pairs (strict all-batches rule; identical to the one-complete-pair ALL rule on this data)'),
    'sidak_any_available': ('extra', 'any_available', 'sidak', 'ANY batch, all shared alleles, #6 Sidak rule A'),
    'sidak_any_complete_pair': ('extra', 'complete_pair_any', 'sidak', 'ANY batch, complete pairs, #6 Sidak rule A'),
}
CLINICAL_COHORTS = {'ANY_complete_pair': 'complete_pair_any', 'ALL_every_retained_batch': 'complete_pair_all'}


def _ranks(frame: pl.DataFrame, value: str, by: list[str], name: str) -> pl.DataFrame:
    return frame.with_columns(pl.col(value).rank('ordinal', descending=True).over(by).cast(pl.Int64).alias(name))


def _side_by_side(rows: pl.DataFrame, keys: list[str], estimate: str, lo: str, hi: str) -> pl.DataFrame:
    """Primary (gene macro) and pooled rows side by side, ranked within each key group."""
    def pick(weighting, prefix):
        return rows.filter(pl.col('weighting') == weighting).select(
            *keys, *SETTING, pl.col(estimate).alias(prefix), pl.col(lo).alias(prefix + '_lo'), pl.col(hi).alias(prefix + '_hi'))
    primary, pooled = pick(PRIMARY, 'gene_macro'), pick('pooled', 'pooled')
    if primary.height != pooled.height or primary.height == 0:
        raise ValueError('Gene-macro and pooled rows must pair one-to-one')
    out = primary.join(pooled, on=[*keys, *SETTING], how='inner', validate='1:1')
    if out.height != primary.height:
        raise ValueError('Gene-macro and pooled rows must pair one-to-one')
    out = _ranks(_ranks(out, 'gene_macro', keys, 'gene_macro_rank'), 'pooled', keys, 'pooled_rank')
    return out.with_columns((pl.col('pooled_rank') - pl.col('gene_macro_rank')).alias('rank_gain_vs_pooled'))


def hit_rate_table(balanced: pl.DataFrame, extra: pl.DataFrame | None = None, rules: dict = HIT_RULES) -> pl.DataFrame:
    """Gene-macro and pooled hit rates per task, rule and setting."""
    parts = []
    for rule, (source, cohort, condition, label) in rules.items():
        if source == 'balanced':
            rows = balanced.filter((pl.col('metric') == 'hit_rate') & (pl.col('population') == cohort))
        else:
            if extra is None:
                continue
            rows = extra.filter((pl.col('cohort') == cohort) & (pl.col('condition') == condition))
        if rows.is_empty():
            continue
        counts = rows.filter(pl.col('weighting') == 'pooled').select('task', *SETTING, 'n_alleles', 'n_genes')
        table = _side_by_side(rows, ['task'], 'estimate', 'gene_boot_lo', 'gene_boot_hi').join(
            counts, on=['task', *SETTING], how='left', validate='1:1')
        parts.append(table.with_columns(rule=pl.lit(rule), rule_label=pl.lit(label),
                                        pooled_n_hits=(pl.col('pooled') * pl.col('n_alleles')).round(0).cast(pl.Int64)))
    if not parts:
        raise ValueError('No hit-rate rows')
    order = ['task', 'rule', 'rule_label', *SETTING, 'n_alleles', 'n_genes', 'gene_macro', 'gene_macro_lo', 'gene_macro_hi',
             'gene_macro_rank', 'pooled', 'pooled_lo', 'pooled_hi', 'pooled_n_hits', 'pooled_rank', 'rank_gain_vs_pooled']
    return pl.concat(parts).select(order).sort('task', 'rule', 'gene_macro_rank')


def score_table(balanced: pl.DataFrame, population: str = 'complete_pair') -> pl.DataFrame:
    """Mean XGB AUROC / PA normalized mAP per setting, gene macro vs pooled."""
    rows = balanced.filter((pl.col('metric') != 'hit_rate') & (pl.col('population') == population))
    counts = rows.filter(pl.col('weighting') == 'pooled').select('task', 'metric', *SETTING, 'n_alleles', 'n_genes')
    table = _side_by_side(rows, ['task', 'metric'], 'estimate', 'gene_boot_lo', 'gene_boot_hi').join(
        counts, on=['task', 'metric', *SETTING], how='left', validate='1:1')
    order = ['task', 'metric', *SETTING, 'n_alleles', 'n_genes', 'gene_macro', 'gene_macro_lo', 'gene_macro_hi', 'gene_macro_rank',
             'pooled', 'pooled_lo', 'pooled_hi', 'pooled_rank', 'rank_gain_vs_pooled']
    return table.with_columns(population=pl.lit(population)).select(order).sort('task', 'gene_macro_rank')


def _clinical(clinical: pl.DataFrame, metric: str, cohort: str, tier: str, prefix: str) -> pl.DataFrame:
    rows = clinical.filter((pl.col('metric') == metric) & (pl.col('cohort') == cohort) & (pl.col('tier') == tier)
                           & pl.col('weighting').is_in(['gene_weighted', 'pooled']))
    wide = rows.pivot(on='weighting', index=['task', 'predictor', *SETTING], values=['estimate', 'lo', 'hi'])
    return wide.select('task', 'predictor', *SETTING,
                       pl.col('estimate_gene_weighted').alias(f'gene_weighted_{prefix}'),
                       pl.col('lo_gene_weighted').alias(f'gene_weighted_{prefix}_lo'),
                       pl.col('hi_gene_weighted').alias(f'gene_weighted_{prefix}_hi'),
                       pl.col('estimate_pooled').alias(f'pooled_{prefix}'),
                       pl.col('lo_pooled').alias(f'pooled_{prefix}_lo'), pl.col('hi_pooled').alias(f'pooled_{prefix}_hi'))


def binary_table(within: pl.DataFrame, clinical: pl.DataFrame, cohorts: dict = CLINICAL_COHORTS) -> pl.DataFrame:
    """Hit-call agreement: within-gene (MH OR, TP enrichment, permutation q) first, then gene-weighted and pooled F1."""
    parts = []
    for cohort, reported in cohorts.items():
        base = within.filter((pl.col('cohort') == cohort) & (pl.col('tier') == 'coarse') & pl.col('estimable'))
        if base.is_empty():
            continue
        table = base.select('task', 'predictor', *SETTING, 'n_labelled', 'n_pathogenic', 'n_benign', 'n_genes', 'informative_genes',
                            'MH_OR', 'within_TP', 'within_TP_expected', 'within_TP_perm_p', 'within_TP_perm_q',
                            'pooled_fisher_p', pl.col('reported_fisher_q').alias('pooled_fisher_q')).join(
            _clinical(clinical, 'F1', cohort, 'coarse', 'F1'), on=['task', 'predictor', *SETTING], how='left', validate='1:1')
        parts.append(table.with_columns(cohort=pl.lit(reported)))
    out = pl.concat(parts)
    return out.select('task', 'predictor', 'cohort', *[c for c in out.columns if c not in ('task', 'predictor', 'cohort')]).sort(
        'task', 'predictor', 'cohort', 'representation', 'channel')


def continuous_table(within: pl.DataFrame, clinical: pl.DataFrame, cohort: str = 'ANY_complete_pair') -> pl.DataFrame:
    """Score agreement: within-gene AUROC and permutation q first, then gene-weighted and pooled AUROC (MWU p/q)."""
    parts = []
    for tier in ['coarse', 'strict']:
        base = within.filter((pl.col('cohort') == cohort) & (pl.col('tier') == tier) & pl.col('estimable'))
        if base.is_empty():
            continue
        table = base.select('task', 'predictor', *SETTING, 'n_pathogenic', 'n_benign', 'n_genes', 'informative_genes',
                            pl.col('stratified_AUROC').alias('within_gene_AUROC'),
                            pl.col('stratified_AUROC_perm_p').alias('within_gene_perm_p'),
                            pl.col('stratified_AUROC_perm_q').alias('within_gene_perm_q'),
                            'pooled_MWU_p', pl.col('reported_MWU_q').alias('pooled_MWU_q')).join(
            _clinical(clinical, 'AUROC', cohort, tier, 'AUROC'), on=['task', 'predictor', *SETTING], how='left', validate='1:1')
        parts.append(table.with_columns(tier=pl.lit(tier)))
    out = pl.concat(parts)
    return out.select('task', 'predictor', 'tier', *[c for c in out.columns if c not in ('task', 'predictor', 'tier')]).sort(
        'task', 'predictor', 'tier', 'representation', 'channel')
