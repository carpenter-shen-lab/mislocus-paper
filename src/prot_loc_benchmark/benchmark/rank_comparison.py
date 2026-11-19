"""Compare how representations rank on two tasks under a paired gene bootstrap.

Issue #10 (reviewer sdcK): does mislocalization detection (XGB AUROC, PA mAP,
calibrated hits) rank representations the same way as localization retrieval
(HPA)? Both tasks are evaluated on whole genes, so uncertainty comes from a gene
bootstrap. Each replicate draws gene multiplicities once from the union of the
genes of both tasks and applies the *same* draw to both, so the two rankings in a
replicate are paired. A gene present in only one task contributes only to that
task.

Every summary is written as a weighted statistic with integer gene weights, so
the all-ones weight vector reproduces the published point estimate exactly:

* ``weighted_median``: median of the multiset in which each allele is repeated
  ``w[gene]`` times (``np.median`` at unit weights).
* ``weighted_mean``: pooled per-allele mean (hit rates).
* ``gene_macro_mean``: mean over genes of per-gene allele means.
* ``hpa_location_score``: per HPA location, mean normalized AP over the query
  genes annotated to it; floored at zero and averaged over the displayed
  locations (the paper's HPA summary). Only the queries are resampled; the
  retrieval database (all reference genes) is fixed.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr


def weighted_median(values, weights) -> np.ndarray:
    """Expanded-multiset median of (n,) values for (B, n) non-negative integer weights."""
    values = np.asarray(values, dtype=float)
    weights = np.atleast_2d(np.asarray(weights))
    if weights.shape[1] != len(values):
        raise ValueError('One weight per value is required')
    if (weights < 0).any() or not np.all(np.equal(np.mod(weights, 1), 0)):
        raise ValueError('Weights must be non-negative integers')
    order = np.argsort(values, kind='stable')
    x = values[order]
    cum = np.cumsum(weights[:, order], axis=1)
    total = cum[:, -1]
    out = np.full(len(weights), np.nan)
    ok = total > 0
    lo_k = (total[ok] - 1) // 2
    hi_k = total[ok] // 2
    c = cum[ok]
    lo = np.array([np.searchsorted(row, k, side='right') for row, k in zip(c, lo_k)])
    hi = np.array([np.searchsorted(row, k, side='right') for row, k in zip(c, hi_k)])
    out[ok] = (x[lo] + x[hi]) / 2
    return out


def weighted_mean(values, weights) -> np.ndarray:
    """Pooled mean of (n,) values for (B, n) weights; NaN where the weight sum is zero."""
    values = np.asarray(values, dtype=float)
    weights = np.atleast_2d(np.asarray(weights, dtype=float))
    den = weights.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, weights @ values / den, np.nan)


def gene_macro_mean(values, gene_index, gene_weights) -> np.ndarray:
    """Mean over genes of per-gene means; ``gene_weights`` is (B, n_genes) over a universe."""
    values = np.asarray(values, dtype=float)
    gene_index = np.asarray(gene_index)
    gene_weights = np.atleast_2d(np.asarray(gene_weights, dtype=float))
    n_genes = gene_weights.shape[1]
    sums = np.bincount(gene_index, weights=values, minlength=n_genes)
    counts = np.bincount(gene_index, minlength=n_genes)
    present = counts > 0
    means = np.where(present, sums / np.maximum(counts, 1), 0.0)
    w = gene_weights * present
    den = w.sum(1)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, w @ means / den, np.nan)


def hpa_location_score(nap, location_index, n_locations, query_weights, *, floor: bool = True) -> np.ndarray:
    """Mean over locations of per-location mean normalized AP (floored at 0 if ``floor``).

    ``nap``: (q,) normalized AP of each (gene, location) query; ``location_index``:
    (q,) index into the displayed locations, or -1 for queries outside them;
    ``query_weights``: (B, q) weights (the multiplicity of each query's gene).
    Locations with zero weight in a replicate are skipped.
    """
    nap = np.asarray(nap, dtype=float)
    location_index = np.asarray(location_index)
    query_weights = np.atleast_2d(np.asarray(query_weights, dtype=float))
    keep = location_index >= 0
    onehot = np.zeros((len(nap), n_locations))
    onehot[np.flatnonzero(keep), location_index[keep]] = 1.0
    num = query_weights @ (onehot * nap[:, None])
    den = query_weights @ onehot
    with np.errstate(invalid='ignore', divide='ignore'):
        per_location = np.where(den > 0, num / den, np.nan)
    if floor:
        per_location = np.where(np.isnan(per_location), np.nan, np.maximum(per_location, 0.0))
    with np.errstate(invalid='ignore'):
        return np.nanmean(per_location, axis=1)


def descending_ranks(scores) -> np.ndarray:
    """Rank 1 = best (highest) along the last axis; ties share the average rank."""
    scores = np.asarray(scores, dtype=float)
    return rankdata(-scores, axis=-1, method='average')


def rank_correlations(a, b) -> dict:
    """Spearman rho and Kendall tau-b between two score vectors over settings."""
    rho, p_rho = spearmanr(a, b)
    tau, p_tau = kendalltau(a, b)
    return {'spearman': float(rho), 'spearman_p': float(p_rho), 'kendall': float(tau), 'kendall_p': float(p_tau)}


def bootstrap_rank_correlations(boot_a, boot_b) -> dict:
    """Per-replicate Spearman and Kendall between (B, S) score matrices."""
    boot_a = np.asarray(boot_a, dtype=float)
    boot_b = np.asarray(boot_b, dtype=float)
    if boot_a.shape != boot_b.shape:
        raise ValueError('Paired replicates must have equal shapes')
    rho = np.full(len(boot_a), np.nan)
    tau = np.full(len(boot_a), np.nan)
    for i, (x, y) in enumerate(zip(boot_a, boot_b)):
        if np.isfinite(x).all() and np.isfinite(y).all():
            rho[i] = spearmanr(x, y)[0]
            tau[i] = kendalltau(x, y)[0]
    return {'spearman': rho, 'kendall': tau}


def pairwise_order(point_a, point_b, boot_a, boot_b, labels) -> list[dict]:
    """For each settings pair: point orders on both tasks and bootstrap flip probabilities.

    ``p_a_flip`` / ``p_b_flip``: share of replicates whose order on that task is
    the reverse of its point order (ties count one half). ``p_tasks_disagree``:
    share of replicates in which the two tasks order the pair differently.
    """
    point_a, point_b = np.asarray(point_a, float), np.asarray(point_b, float)
    boot_a, boot_b = np.asarray(boot_a, float), np.asarray(boot_b, float)
    rows = []
    for i, j in itertools.combinations(range(len(labels)), 2):
        sa, sb = np.sign(point_a[i] - point_a[j]), np.sign(point_b[i] - point_b[j])
        da, db = np.sign(boot_a[:, i] - boot_a[:, j]), np.sign(boot_b[:, i] - boot_b[:, j])
        flip_a = np.mean(np.where(da == 0, .5, da != sa)) if sa else np.nan
        flip_b = np.mean(np.where(db == 0, .5, db != sb)) if sb else np.nan
        disagree = np.mean(np.where((da == 0) | (db == 0), .5, da != db))
        rows.append({'setting_i': labels[i], 'setting_j': labels[j], 'a_order': int(sa), 'b_order': int(sb),
                     'discordant': bool(sa and sb and sa != sb), 'p_a_flip': float(flip_a), 'p_b_flip': float(flip_b),
                     'p_tasks_disagree': float(disagree)})
    return rows


def interval(values, axis=0) -> tuple[np.ndarray, np.ndarray]:
    """2.5 and 97.5 percentiles, ignoring NaN."""
    with np.errstate(invalid='ignore'):
        lo, hi = np.nanpercentile(values, [2.5, 97.5], axis=axis)
    return lo, hi
