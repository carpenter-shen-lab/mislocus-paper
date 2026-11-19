"""Clinical and predictor agreement of per-variant scores and hit calls for a declared variant cohort (issue #39).

The report workflow (``workflows/clinical.py``, ``pipeline/reports/27_gene_balanced_tables.py``) evaluates clinical agreement on complete
pairs (``complete_pair_any``). This module computes the same statistics, with the same code, for any cohort of the
``clinical-alleles`` table (``any_available`` = all available variants, ``complete_pair_any`` = complete pairs, kept as the
sensitivity analysis):

* pooled: two-sided Mann-Whitney U of the score (P/LP vs B/LB), the AUROC it implies, one-sided Fisher test of the hit calls,
  precision, recall and F1 (as ``workflows/clinical.py``);
* within gene: stratified (within-gene) AUROC of the score and its label-permutation p, Mantel-Haenszel OR and the within-gene
  TP permutation p of the hits (``gene_balanced.within_gene_agreement``, same permutations and seed as the reports);
* BH q-values over the settings of each family (task x predictor x tier), as the reports.
Every setting of a task must share the cohort's alleles (true for all available variants and for complete pairs).
"""
from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import fisher_exact, mannwhitneyu

from . import gene_balanced as gb

COHORTS = ('any_available', 'complete_pair_any')


def cohort_statistics(alleles: pl.DataFrame, task: str, cohort: str, settings: list[tuple[str, str]], predictors: list[str],
                      *, tier: str = 'coarse', n_perm: int = 2000, seed: int = 0) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(pooled, within) statistics per setting and predictor for one task and cohort; q-values over the given settings."""
    if cohort not in COHORTS:
        raise ValueError(cohort)
    a = alleles.filter(pl.col('cohort') == cohort)
    pooled, within = [], []
    for predictor in predictors:
        part = a.filter(pl.col('predictor') == predictor)
        label = part.select('allele', pl.col(f'{tier}_label').alias('label')).unique('allele').sort('allele')
        ref_alleles = None
        S, H = [], []
        for rep, ch in settings:
            p = part.filter((pl.col('representation') == rep) & (pl.col('channel') == ch)).sort('allele')
            if ref_alleles is None:
                ref_alleles = p['allele']
            elif not p['allele'].equals(ref_alleles):
                raise ValueError(f'{task}/{cohort}/{predictor}: {rep}/{ch} does not share the cohort alleles')
            S.append(p['mean_score'].to_numpy().astype(float))
            H.append(p['hit'].cast(pl.Float64).to_numpy())
        lab = dict(label.iter_rows())
        alle = ref_alleles.to_numpy()
        y_all = np.array([lab.get(x) for x in alle], dtype=object)
        keep = np.isin(y_all, ['Pathogenic', 'Benign'])
        y = (y_all[keep] == 'Pathogenic').astype(int)
        scores = np.column_stack(S)[keep]
        hits = np.column_stack(H)[keep]
        genes = gb.gene_from_allele(alle[keep])
        estimable = y.sum() >= 2 and (1 - y).sum() >= 2
        st = gb.within_gene_agreement(y, hits, scores, genes, n_perm=n_perm, seed=seed) if estimable else {}
        for s, (rep, ch) in enumerate(settings):
            pos, neg = scores[y == 1, s], scores[y == 0, s]
            mw = mannwhitneyu(pos, neg, alternative='two-sided', method='auto', use_continuity=True) if estimable else None
            h = hits[:, s].astype(bool)
            tp, fp = int((h & (y == 1)).sum()), int((h & (y == 0)).sum())
            fn, tn = int(y.sum()) - tp, int((1 - y).sum()) - fp
            pooled.append({'task': task, 'cohort': cohort, 'predictor': predictor, 'tier': tier, 'representation': rep, 'channel': ch,
                           'n_labelled': int(keep.sum()), 'n_pathogenic': int(y.sum()), 'n_benign': int((1 - y).sum()),
                           'n_genes': len(set(genes)), 'estimable': bool(estimable),
                           'U': float(mw.statistic) if mw else None, 'MWU_p': float(mw.pvalue) if mw else None,
                           'pooled_AUROC': float(mw.statistic) / (len(pos) * len(neg)) if mw else None,
                           'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
                           'precision': tp / (tp + fp) if tp + fp else None, 'recall': tp / (tp + fn) if tp + fn else None,
                           'F1': 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None,
                           'fisher_p': float(fisher_exact([[tp, fp], [fn, tn]], alternative='greater').pvalue) if estimable else None})
            row = {'task': task, 'cohort': cohort, 'predictor': predictor, 'tier': tier, 'representation': rep, 'channel': ch,
                   'n_labelled': int(keep.sum()), 'n_pathogenic': int(y.sum()), 'n_benign': int((1 - y).sum()), 'estimable': bool(estimable)}
            for k, v in st.items():
                row[k] = float(v[s]) if isinstance(v, np.ndarray) else v
            within.append(row)
    pooled, within = pl.DataFrame(pooled, infer_schema_length=None), pl.DataFrame(within, infer_schema_length=None)
    q = []
    for (pr,), part in pooled.with_row_index().group_by(['predictor'], maintain_order=True):
        q.append(part.select('index').with_columns(MWU_q=pl.Series(gb.benjamini_hochberg(part['MWU_p'].cast(pl.Float64).to_numpy())),
                                                   fisher_q=pl.Series(gb.benjamini_hochberg(part['fisher_p'].cast(pl.Float64).to_numpy()))))
    pooled = pooled.with_row_index().join(pl.concat(q), on='index').drop('index')
    q = []
    for (pr,), part in within.with_row_index().group_by(['predictor'], maintain_order=True):
        q.append(part.select('index').with_columns(
            stratified_AUROC_perm_q=pl.Series(gb.benjamini_hochberg(part['stratified_AUROC_perm_p'].cast(pl.Float64).to_numpy())),
            within_TP_perm_q=pl.Series(gb.benjamini_hochberg(part['within_TP_perm_p'].cast(pl.Float64).to_numpy()))))
    within = within.with_row_index().join(pl.concat(q), on='index').drop('index')
    return pooled, within
