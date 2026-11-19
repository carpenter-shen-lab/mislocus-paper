"""Reference-protein (gene)-balanced summaries of per-allele benchmark results.

Variants are nested in reference proteins (genes) and some genes contribute many
variants, so pooled per-allele averages are implicitly gene-weighted by variant
count. This module re-weights the same per-allele values without changing any
score, threshold or hit call:

* ``pooled``: every allele has weight 1 (the original summary).
* ``gene_macro``: average within each gene, then across genes (each gene weight 1).
* ``balanced_k{k}``: draw at most ``k`` alleles per gene without replacement and
  pool them; repeated ``n_draws`` times. Its expectation for an average is the
  gene-mean average with gene weights ``min(k, n_gene)`` (so k=1 equals the
  gene macro-average); the draws give the variant-selection interval.

Confidence intervals come from a gene-level bootstrap: whole genes are
resampled with replacement (as in the gene-clustered bootstrap used for the
localization-label metrics), because variants of one gene are not independent.
All settings are evaluated on the same draws, so rankings are paired.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import fisher_exact, kendalltau, mannwhitneyu

DEFAULT_KS = (1, 3, 5)


def gene_from_allele(alleles) -> np.ndarray:
    """Gene symbol = text before the first underscore of ``GENE_variant``."""
    out = []
    for allele in alleles:
        if not isinstance(allele, str):
            raise ValueError('Allele identities must be strings')
        gene, sep, variant = allele.partition('_')
        if not sep or not gene.strip() or not variant.strip() or gene != gene.strip():
            raise ValueError(f'Allele identity is not GENE_variant: {allele!r}')
        out.append(gene)
    return np.asarray(out, dtype=object)


def gene_codes(genes) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sorted unique genes, integer code per allele, alleles per gene."""
    names, codes, counts = np.unique(np.asarray(genes, dtype=object).astype(str), return_inverse=True, return_counts=True)
    return names, codes, counts


def imbalance_summary(genes, *, top: int = 10) -> dict:
    """Distribution of variants per gene and the share held by the largest genes."""
    names, _, counts = gene_codes(genes)
    if not len(names):
        raise ValueError('No alleles')
    order = np.argsort(-counts, kind='stable')
    n = int(counts.sum())
    sorted_counts = np.sort(counts)
    cum = np.cumsum(sorted_counts)
    m = len(counts)
    gini = float((m + 1 - 2 * cum.sum() / cum[-1]) / m)
    return {'n_alleles': n, 'n_genes': len(names), 'min_per_gene': int(counts.min()),
            'q25_per_gene': float(np.percentile(counts, 25)), 'median_per_gene': float(np.median(counts)),
            'mean_per_gene': float(counts.mean()), 'q75_per_gene': float(np.percentile(counts, 75)),
            'max_per_gene': int(counts.max()), 'genes_with_1': int((counts == 1).sum()),
            'genes_with_ge5': int((counts >= 5).sum()), 'genes_with_ge10': int((counts >= 10).sum()),
            f'top{top}_alleles': int(counts[order[:top]].sum()),
            f'top{top}_share': float(counts[order[:top]].sum() / n),
            'effective_n_genes': float(n ** 2 / (counts.astype(float) ** 2).sum()),
            'gini_alleles_per_gene': gini,
            f'top{top}_genes': ';'.join(f'{names[i]}:{counts[i]}' for i in order[:top])}


def balanced_masks(codes: np.ndarray, k: int, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Boolean (n_draws, n) masks selecting min(k, n_gene) random alleles per gene."""
    codes = np.asarray(codes)
    n = len(codes)
    starts = np.concatenate([[0], np.cumsum(np.bincount(codes))[:-1]])
    keys = codes[None, :] + rng.random((n_draws, n))
    order = np.argsort(keys, axis=1)
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.broadcast_to(np.arange(n), order.shape), axis=1)
    return (ranks - starts[codes][None, :]) < k


def gene_bootstrap_counts(n_genes: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_genes) multiplicities of genes drawn with replacement."""
    return rng.multinomial(n_genes, np.full(n_genes, 1 / n_genes), size=n_boot)


def _interval(values: np.ndarray, axis=0) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(invalid='ignore'):
        lo, hi = np.nanpercentile(values, [2.5, 97.5], axis=axis)
    return lo, hi


def balanced_means(values, genes, *, ks=DEFAULT_KS, n_draws: int = 1000, n_boot: int = 2000, seed: int = 0) -> dict:
    """Pooled, gene-macro and variant-balanced averages of a (n_alleles, n_settings) matrix.

    Returns ``{weighting: {'estimate', 'draw_mean', 'draw_lo', 'draw_hi', 'boot_lo',
    'boot_hi', 'draws', 'boots'}}`` with (n_settings,) arrays; ``draws`` holds the
    per-draw values for balanced weightings and ``boots`` the gene-bootstrap values.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if not np.isfinite(values).all():
        raise ValueError('Values must be finite')
    names, codes, counts = gene_codes(genes)
    if len(codes) != len(values):
        raise ValueError('One gene per allele row is required')
    sums = np.zeros((len(names), values.shape[1]))
    np.add.at(sums, codes, values)
    means = sums / counts[:, None]
    rng = np.random.default_rng(seed)
    boot = gene_bootstrap_counts(len(names), n_boot, rng)
    out = {}
    pooled_boot = (boot @ sums) / (boot @ counts)[:, None]
    out['pooled'] = {'estimate': values.mean(0), 'boots': pooled_boot}
    out['gene_macro'] = {'estimate': means.mean(0), 'boots': (boot @ means) / len(names)}
    for k in ks:
        weight = np.minimum(k, counts).astype(float)
        masks = balanced_masks(codes, k, n_draws, rng).astype(float)
        draws = (masks @ values) / masks.sum(1, keepdims=True)
        out[f'balanced_k{k}'] = {'estimate': (weight @ means) / weight.sum(), 'draws': draws,
                                 'boots': (boot @ (weight[:, None] * means)) / (boot @ weight)[:, None]}
    for result in out.values():
        result['boot_lo'], result['boot_hi'] = _interval(result['boots'])
        if 'draws' in result:
            result['draw_mean'] = result['draws'].mean(0)
            result['draw_lo'], result['draw_hi'] = _interval(result['draws'])
    return out


def weighted_binary(y, hits, weights) -> dict:
    """Weighted precision/recall/F1 for (n,) labels, (n, S) hits and (D, n) weights."""
    y = np.asarray(y, dtype=float)
    hits = np.asarray(hits, dtype=float)
    weights = np.atleast_2d(np.asarray(weights, dtype=float))
    tp = weights @ (y[:, None] * hits)
    fp = weights @ ((1 - y)[:, None] * hits)
    pos = (weights @ y)[:, None]
    neg = (weights @ (1 - y))[:, None]
    fn = pos - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = np.where(pos > 0, tp / pos, np.nan)
        f1 = np.where((pos > 0) & (neg > 0), 2 * tp / (2 * tp + fp + fn), np.nan)
        hit_rate_benign = np.where(neg > 0, fp / neg, np.nan)
    return {'precision': precision, 'recall': recall, 'F1': f1, 'hit_rate_benign': hit_rate_benign}


def weighted_auroc(y, scores, weights) -> np.ndarray:
    """Weighted P-vs-B AUROC (ties count one half) for (n, S) scores and (D, n) weights."""
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 1:
        scores = scores[:, None]
    weights = np.atleast_2d(np.asarray(weights, dtype=float))
    out = np.full((weights.shape[0], scores.shape[1]), np.nan)
    for s in range(scores.shape[1]):
        order = np.argsort(scores[:, s], kind='stable')
        x = scores[order, s]
        starts = np.flatnonzero(np.concatenate([[True], x[1:] != x[:-1]]))
        w = weights[:, order]
        pos = np.add.reduceat(w * y[order], starts, axis=1)
        neg = np.add.reduceat(w * ~y[order], starts, axis=1)
        below = np.cumsum(neg, axis=1) - neg
        total = pos.sum(1) * neg.sum(1)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[:, s] = np.where(total > 0, (pos * (below + .5 * neg)).sum(1) / total, np.nan)
    return out


def _within_gene_pairs(y, codes):
    """Index arrays (i, j) of within-gene ordered pairs i != j."""
    order = np.argsort(codes, kind='stable')
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    left, right = [], []
    for block in np.split(order, bounds):
        if len(block) > 1:
            i, j = np.meshgrid(block, block, indexing='ij')
            keep = i != j
            left.append(i[keep])
            right.append(j[keep])
    if not left:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(left), np.concatenate(right)


def _permute_within(y, codes, rng):
    base = np.argsort(codes, kind='stable')
    shuffled = np.argsort(codes + rng.random(len(codes)), kind='stable')
    out = np.empty_like(y)
    out[base] = y[shuffled]
    return out


def within_gene_agreement(y, hits, scores, genes, *, n_perm: int = 2000, seed: int = 0) -> dict:
    """Gene-stratified agreement with labels; P/B labels permuted within genes.

    Only genes with at least one pathogenic and one benign allele are informative.
    ``stratified_AUROC`` pools within-gene P/B score comparisons (ties one half);
    its two-sided p tests distance from 0.5. Binary hits use the Mantel-Haenszel
    odds ratio; the one-sided (greater) p uses the within-gene TP count, i.e. the
    conditional CMH statistic. Permutation p-values are (1 + #extreme)/(1 + n_perm).
    """
    y = np.asarray(y, dtype=int)
    hits = np.asarray(hits, dtype=float)
    scores = np.asarray(scores, dtype=float)
    _, codes, _ = gene_codes(genes)
    n_settings = hits.shape[1]
    pos_g = np.bincount(codes, weights=y)
    neg_g = np.bincount(codes, weights=1 - y)
    informative = (pos_g > 0) & (neg_g > 0)
    keep = informative[codes]
    result = {'informative_genes': int(informative.sum()), 'informative_alleles': int(keep.sum()),
              'informative_pathogenic': int(y[keep].sum()), 'informative_benign': int((1 - y[keep]).sum())}
    nan = np.full(n_settings, np.nan)
    if not informative.any():
        return result | {k: nan for k in ['stratified_AUROC', 'stratified_AUROC_perm_p', 'MH_OR', 'within_TP',
                                          'within_TP_expected', 'within_TP_perm_p']}
    y_i, h_i, x_i, c_i = y[keep], hits[keep], scores[keep], codes[keep]
    left, right = _within_gene_pairs(y_i, c_i)
    compare = (np.sign(x_i[left] - x_i[right]) + 1) / 2  # 1 if left > right, .5 tie

    def auroc(labels):
        mask = labels[left] * (1 - labels[right])
        return (mask @ compare) / mask.sum()

    def tp(labels):
        return labels @ h_i

    n_g = np.bincount(c_i)
    hits_g = np.zeros((len(n_g), n_settings))
    np.add.at(hits_g, c_i, h_i)
    pos_i = np.bincount(c_i, weights=y_i)
    expected_tp = ((pos_i / np.where(n_g > 0, n_g, 1))[:, None] * hits_g).sum(0)
    a = np.zeros((len(n_g), n_settings))
    np.add.at(a, c_i, y_i[:, None] * h_i)                      # P & hit
    b = hits_g - a                                              # B & hit
    c = pos_i[:, None] - a                                      # P & no hit
    d = (n_g - pos_i)[:, None] - b                              # B & no hit
    with np.errstate(invalid='ignore', divide='ignore'):
        nn = np.where(n_g > 0, n_g, 1)[:, None]
        mh_or = (a * d / nn).sum(0) / (b * c / nn).sum(0)
    observed_auc, observed_tp = auroc(y_i), tp(y_i)
    rng = np.random.default_rng(seed)
    extreme_auc = np.zeros(n_settings)
    extreme_tp = np.zeros(n_settings)
    for _ in range(n_perm):
        permuted = _permute_within(y_i, c_i, rng)
        extreme_auc += np.abs(auroc(permuted) - .5) >= np.abs(observed_auc - .5) - 1e-12
        extreme_tp += tp(permuted) >= observed_tp - 1e-9
    return result | {'stratified_AUROC': observed_auc, 'stratified_AUROC_perm_p': (1 + extreme_auc) / (1 + n_perm),
                     'MH_OR': mh_or, 'within_TP': observed_tp, 'within_TP_expected': expected_tp,
                     'within_TP_perm_p': (1 + extreme_tp) / (1 + n_perm)}


def balanced_agreement(y, hits, scores, genes, *, ks=DEFAULT_KS, n_draws: int = 1000, n_boot: int = 2000,
                       seed: int = 0) -> dict:
    """Pooled, gene-weighted and variant-balanced label agreement for every setting.

    ``y`` is 1 for pathogenic and 0 for benign; ``hits``/``scores`` are (n, S).
    Gene weighting gives each gene total weight 1 split evenly over its labelled
    alleles. Returns ``{weighting: {metric: {'estimate', 'lo', 'hi', ...}}}``
    where balanced weightings report the mean over draws with the draw interval,
    and pooled/gene-weighted carry gene-bootstrap intervals.
    """
    y = np.asarray(y, dtype=int)
    hits = np.asarray(hits, dtype=float)
    scores = np.asarray(scores, dtype=float)
    names, codes, counts = gene_codes(genes)
    if not (len(y) == len(hits) == len(scores) == len(codes)):
        raise ValueError('Labels, hits, scores and genes must align')
    rng = np.random.default_rng(seed)
    boot = gene_bootstrap_counts(len(names), n_boot, rng).astype(float)

    def metrics(weights):
        return weighted_binary(y, hits, weights) | {'AUROC': weighted_auroc(y, scores, weights)}

    out = {}
    for name, unit in [('pooled', np.ones(len(y))), ('gene_weighted', 1 / counts[codes])]:
        point = {k: v[0] for k, v in metrics(unit[None, :]).items()}
        boots = metrics(boot[:, codes] * unit[None, :])
        out[name] = {}
        for metric, value in point.items():
            lo, hi = _interval(boots[metric])
            out[name][metric] = {'estimate': value, 'lo': lo, 'hi': hi, 'boots': boots[metric]}
    for k in ks:
        draws = metrics(balanced_masks(codes, k, n_draws, rng).astype(float))
        out[f'balanced_k{k}'] = {}
        for metric, value in draws.items():
            lo, hi = _interval(value)
            with np.errstate(invalid='ignore'):
                out[f'balanced_k{k}'][metric] = {'estimate': np.nanmean(value, 0), 'lo': lo, 'hi': hi, 'draws': value}
    return out


def pooled_tests(y, hits, scores) -> dict:
    """The original pooled one-sided Fisher (hits) and two-sided MWU (scores) p-values."""
    y = np.asarray(y, dtype=bool)
    hits = np.asarray(hits, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    fisher, mwu = [], []
    for s in range(hits.shape[1]):
        tp, fp = int((hits[:, s] & y).sum()), int((hits[:, s] & ~y).sum())
        fn, tn = int(y.sum()) - tp, int((~y).sum()) - fp
        fisher.append(fisher_exact([[tp, fp], [fn, tn]], alternative='greater').pvalue if y.sum() >= 2 and (~y).sum() >= 2 else np.nan)
        mwu.append(mannwhitneyu(scores[y, s], scores[~y, s], alternative='two-sided').pvalue if y.sum() >= 2 and (~y).sum() >= 2 else np.nan)
    return {'fisher_p': np.asarray(fisher, float), 'MWU_p': np.asarray(mwu, float)}


def benjamini_hochberg(p) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    finite = np.flatnonzero(np.isfinite(p))
    if not len(finite):
        return q
    values = p[finite]
    order = np.argsort(values)
    adjusted = np.minimum.accumulate((values[order] * len(values) / np.arange(1, len(values) + 1))[::-1])[::-1]
    q[finite[order]] = np.minimum(adjusted, 1)
    return q


def _top(values, n):
    order = np.argsort(-np.asarray(values, dtype=float), kind='stable')
    return set(order[:n].tolist())


def ranking_agreement(reference, other, *, tops=(1, 3)) -> dict:
    """Kendall tau-b and top-n overlap between two (S,) setting scores (higher is better)."""
    reference = np.asarray(reference, dtype=float)
    other = np.asarray(other, dtype=float)
    ok = np.isfinite(reference) & np.isfinite(other)
    tau = kendalltau(reference[ok], other[ok]).statistic if ok.sum() >= 3 else np.nan
    out = {'kendall_tau': float(tau)}
    for n in tops:
        out[f'top{n}_overlap'] = len(_top(np.where(ok, reference, -np.inf), n) & _top(np.where(ok, other, -np.inf), n))
    return out


def draw_rank_stability(reference, draws, *, tops=(1, 3)) -> dict:
    """Agreement of each resampled (D, S) ranking with the reference ranking."""
    draws = np.asarray(draws, dtype=float)
    rows = [ranking_agreement(reference, row, tops=tops) for row in draws if np.isfinite(row).sum() >= 3]
    if not rows:
        return {'n_draws': 0}
    taus = np.array([r['kendall_tau'] for r in rows])
    out = {'n_draws': len(rows), 'tau_median': float(np.nanmedian(taus)),
           'tau_lo': float(np.nanpercentile(taus, 2.5)), 'tau_hi': float(np.nanpercentile(taus, 97.5))}
    for n in tops:
        out[f'top{n}_same_fraction'] = float(np.mean([r[f'top{n}_overlap'] == n for r in rows]))
    return out
