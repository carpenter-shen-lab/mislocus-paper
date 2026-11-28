"""Within-gene agreement on the Table 2 convention, pair-weighted and gene-balanced, for every table that shows a ClinVar or
predictor star (issue #39, clinical-align, 2026-11-17).

Convention (Table 2 / Table 4): P/B labels permuted within genes, 2,000 permutations, seed 0, two-sided (|stat - 0.5|),
BH per task x label source x statistic over all scored settings of the family.

* pair-weighted AUROC = pooled within-gene P>B comparisons / all within-gene P/B comparisons (``stratified_AUROC``)
* gene-balanced AUROC = mean of the per-gene AUROCs over the genes with both classes
Both statistics use the same permutations as ``gene_balanced.within_gene_agreement`` (same allele order, same random stream),
so the pair-weighted p reproduces ``runs/issue-39/clinical-allvariants/within.csv`` exactly (asserted).

Families
* ``main``: the settings of Tables 2 and 4 (``clinical_allvariants.load``: #28 report + #33/#37 fine-tuned channel grid), 26 XGB
  and 23 PA (Intensity GFP is not meaningful under PA and is left out of the PA family, as in the predictor columns).
  Used by Table 2/4 (ClinVar PA column), Table 7 (hits-screening), Table 13 (channel grid).
* ``nogfp``: the NOGFP report set runs/issue-29/reports/main28 (#28 settings and the four context-only settings), ClinVar only,
  PA without Intensity GFP. Used by Table 14 (context-only).
Also kept for comparison: the one-sided unadjusted p (``p1_*``, the former Table 7 / Table 13 convention).

Usage: python clinvar_wg.py OUT_DIR [--cohort any_available|complete_pair_any ...]
Writes OUT_DIR/clinvar-wg.csv and OUT_DIR/check.txt.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(HERE))
from prot_loc_benchmark.benchmark import gene_balanced as gb  # noqa: E402
import clinical_allvariants as CA  # noqa: E402

RUNS = CA.RUNS
NOGFP = RUNS / 'issue-29/reports/main28'
PREDICTORS = CA.PREDICTORS
NOT_MEANINGFUL = {('pa', 'intensity_only', 'GFP')}
OUT_DEFAULT = RUNS / 'issue-39/clinical-align'


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n); run = 1.0
    for k in range(n - 1, -1, -1):
        run = min(run, p[o[k]] * n / (k + 1)); q[o[k]] = run
    return q


def assemble(alleles: pl.DataFrame, cohort: str, settings, predictor: str, tier: str = 'coarse'):
    """y, scores (n, S) and genes exactly as clinical_cohort.cohort_statistics builds them."""
    part = alleles.filter((pl.col('cohort') == cohort) & (pl.col('predictor') == predictor))
    label = part.select('allele', pl.col(f'{tier}_label').alias('label')).unique('allele').sort('allele')
    ref, S = None, []
    for rep, ch in settings:
        p = part.filter((pl.col('representation') == rep) & (pl.col('channel') == ch)).sort('allele')
        if ref is None:
            ref = p['allele']
        elif not p['allele'].equals(ref):
            raise ValueError(f'{cohort}/{predictor}: {rep}/{ch} does not share the cohort alleles')
        S.append(p['mean_score'].to_numpy().astype(float))
    lab = dict(label.iter_rows())
    alle = ref.to_numpy()
    y_all = np.array([lab.get(x) for x in alle], dtype=object)
    keep = np.isin(y_all, ['Pathogenic', 'Benign'])
    return (y_all[keep] == 'Pathogenic').astype(int), np.column_stack(S)[keep], gb.gene_from_allele(alle[keep])


def two_statistics(y, scores, genes, *, n_perm: int = 2000, seed: int = 0) -> dict:
    """Pair-weighted and gene-balanced within-gene AUROC with the permutations of gene_balanced.within_gene_agreement."""
    _, codes, _ = gb.gene_codes(genes)
    pos_g = np.bincount(codes, weights=y); neg_g = np.bincount(codes, weights=1 - y)
    informative = (pos_g > 0) & (neg_g > 0)
    keep = informative[codes]
    y_i, x_i, c_i = y[keep], scores[keep], codes[keep]
    assert not np.isnan(x_i).any()
    left, right = gb._within_gene_pairs(y_i, c_i)
    compare = (np.sign(x_i[left] - x_i[right]) + 1) / 2          # (pairs, S)
    _, pg = np.unique(c_i[left], return_inverse=True)            # gene index of each pair
    G = pg.max() + 1
    M = sparse.csr_matrix((np.ones(len(pg)), (pg, np.arange(len(pg)))), shape=(G, len(pg)))

    def stats(labels):
        mask = labels[left] * (1 - labels[right])
        w = (mask @ compare) / mask.sum()
        per = (M @ (mask[:, None] * compare)) / (M @ mask)[:, None]
        return w, per.mean(0)

    w_obs, m_obs = stats(y_i)
    rng = np.random.default_rng(seed)
    S = scores.shape[1]
    e2w, e2m, e1w, e1m = (np.zeros(S) for _ in range(4))
    for _ in range(n_perm):
        w, m = stats(gb._permute_within(y_i, c_i, rng))
        e2w += np.abs(w - .5) >= np.abs(w_obs - .5) - 1e-12
        e2m += np.abs(m - .5) >= np.abs(m_obs - .5) - 1e-12
        e1w += w >= w_obs - 1e-12
        e1m += m >= m_obs - 1e-12
    f = lambda e: (1 + e) / (1 + n_perm)  # noqa: E731
    return {'n_genes': int(informative.sum()), 'w': w_obs, 'p2_w': f(e2w), 'p1_w': f(e1w), 'm': m_obs, 'p2_m': f(e2m), 'p1_m': f(e1m)}


def family_rows(family, task, cohort, alleles, settings, predictors):
    rows = []
    fam = [k for k in settings if (task, *k) not in NOT_MEANINGFUL]
    for predictor in predictors:
        y, sc, genes = assemble(alleles, cohort, fam, predictor)
        st = two_statistics(y, sc, genes)
        q_w, q_m = bh(st['p2_w']), bh(st['p2_m'])
        for s, (rep, ch) in enumerate(fam):
            rows.append({'family': family, 'cohort': cohort, 'task': task, 'predictor': predictor, 'representation': rep, 'channel': ch,
                         'family_size': len(fam), 'n_genes': st['n_genes'],
                         'w': st['w'][s], 'p2_w': st['p2_w'][s], 'q_w': q_w[s], 'p1_w': st['p1_w'][s],
                         'm': st['m'][s], 'p2_m': st['p2_m'][s], 'q_m': q_m[s], 'p1_m': st['p1_m'][s]})
    return rows


def compute(cohorts=('any_available',)) -> pl.DataFrame:
    sys.path.insert(0, str(ROOT / 'paper/items'))
    import registry as R   # EXCLUDED_SETTINGS / EXCLUDED_REPRESENTATIONS: left out of every family (DINOv3 ViT-B, 2026-11-18)
    rows = []
    for cohort in cohorts:
        for task in ('xgb', 'pa'):
            a, settings = CA.load(task)
            rows += family_rows('main', task, cohort, a, [k for k in settings if not R.excluded(*k)], PREDICTORS)
            n = pl.read_parquet(NOGFP / task / 'clinical-alleles.parquet')
            nset = [k for k in n.select('representation', 'channel').unique(maintain_order=True).iter_rows() if not R.excluded(*k)]
            rows += family_rows('nogfp', task, cohort, n, nset, ['clinvar'])
    return pl.DataFrame(rows)


def check(t: pl.DataFrame) -> list[str]:
    """Pair-weighted AUROC and p reproduce within.csv (Table 2/4) exactly; the main-family weighted q equals BH of within.csv p."""
    w = pl.read_csv(RUNS / 'issue-39/clinical-allvariants/within.csv')
    m = t.filter((pl.col('family') == 'main') & pl.col('cohort').is_in(w['cohort'].unique().to_list())).join(w, on=['task', 'cohort', 'predictor', 'representation', 'channel'], how='left')
    assert m['stratified_AUROC'].null_count() == 0, 'setting missing in within.csv'
    da = float((m['w'] - m['stratified_AUROC']).abs().max()); dp = float((m['p2_w'] - m['stratified_AUROC_perm_p']).abs().max())
    assert da < 1e-12 and dp < 1e-12, (da, dp)
    lines = [f'main family: pair-weighted AUROC and two-sided p vs within.csv, {m.height} rows: max |diff| {da:.2g} / {dp:.2g}']
    # the pa family drops Intensity GFP: q differs from within.csv q (24 settings) only through the family
    for (task, cohort), g in m.group_by('task', 'cohort'):
        x = g.filter(pl.col('predictor') == 'clinvar')
        d = float((x['q_w'] - x['stratified_AUROC_perm_q']).abs().max())
        flips = x.filter((pl.col('q_w') < .05) != (pl.col('stratified_AUROC_perm_q') < .05)).height
        lines.append(f'{task} {cohort} ClinVar: family {x["family_size"][0]} settings, max |q - within.csv q| {d:.3g}, calls at 0.05 that differ: {flips}')
    return lines


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--cohort', nargs='+', default=['any_available', 'complete_pair_any'])
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t = compute(tuple(a.cohort))
    t.write_csv(a.out / 'clinvar-wg.csv')
    lines = check(t)
    (a.out / 'check.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
