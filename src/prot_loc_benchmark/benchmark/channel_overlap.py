"""Protein-channel attribution of hits: GFP-only vs all-channel settings (issue #21).

For one representation scored on the protein (GFP) channel only and on all
channels, the two settings are compared on the same alleles (one cohort of one
hit-cohort report, so both settings share the support):

* ``overlap_stats``: the 2x2 table of GFP hit vs ALL hit, Jaccard, Cohen's kappa,
  exact McNemar, the shares of each setting's hits also called by the other, and
  the Spearman correlation of the per-allele scores.
* ``overlap_bootstrap``: gene-bootstrap 95% intervals of those statistics (whole
  genes resampled with replacement, as in ``gene_balanced``).
* ``group_enrichment``: for the groups ``both``, ``gfp_only``, ``all_only`` and
  ``neither`` (and the any-GFP / any-ALL hit sets): size, gene concentration,
  ClinVar P/LP share among P/LP + B/LB alleles with a gene-bootstrap interval and
  a within-gene permutation test (``gene_balanced.within_gene_agreement``), and
  counts of localization-label positives.
* ``group_contrast``: GFP-only vs ALL-only directly, on the discordant alleles.

The functions take aligned arrays and never change a score or hit call. "GFP"
and "ALL" name the two sides; any pair of settings (for example frozen SubCell
2-channel vs 4-channel) can be passed.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest, fisher_exact, spearmanr

from prot_loc_benchmark.benchmark.gene_balanced import (
    gene_bootstrap_counts,
    gene_codes,
    imbalance_summary,
    within_gene_agreement,
)

GROUPS = ("both", "gfp_only", "all_only", "neither")
HIT_SETS = ("gfp_hit", "all_hit")
OVERLAP_METRICS = ("gfp_rate", "all_rate", "rate_difference", "jaccard", "kappa",
                   "all_hits_in_gfp", "gfp_hits_in_all", "spearman")


STAINS = ("DNA", "AGP", "Mito")
FAMILIES = ("GFP", "DNA", "AGP", "Mito", "shape_other")


def feature_family(name: str) -> dict[str, float]:
    """Channel-family weights of one CellProfiler feature (sum 1).

    Uses the keywords of ``classification.channels``: any feature naming GFP
    (including GFP-stain correlations) is GFP; otherwise its weight is split
    equally over the stains it names (e.g. ``Correlation_DNA_AGP``); features
    naming no channel (AreaShape, Neighbors, ...) are ``shape_other``.
    """
    from prot_loc_benchmark.classification.channels import _STAIN_KEYWORDS, _has_gfp

    if _has_gfp(name):
        return {"GFP": 1.0}
    stains = [s for s in STAINS if _STAIN_KEYWORDS[s].lower() in name.lower()]
    if not stains:
        return {"shape_other": 1.0}
    return {s: 1 / len(stains) for s in stains}


def is_intensity_feature(name: str) -> bool:
    """#4 plan 2 rule: ``*_Intensity_*`` except MassDisplacement, and ``*_Location_*Intensity*``."""
    return ("_Intensity_" in name and "MassDisplacement" not in name) or (
        "_Location_" in name and "Intensity" in name.split("_Location_", 1)[1])


def family_shares(gains: dict[str, float]) -> dict[str, float]:
    """Share of total gain per family, and of non-GFP intensity, for one classifier."""
    total = float(sum(gains.values()))
    out = dict.fromkeys(FAMILIES, 0.0) | {"nonGFP_intensity": 0.0, "GFP_intensity": 0.0}
    if total <= 0:
        return {k: np.nan for k in out}
    for name, gain in gains.items():
        for family, weight in feature_family(name).items():
            out[family] += weight * gain / total
        if is_intensity_feature(name):
            out["GFP_intensity" if "GFP" in feature_family(name) else "nonGFP_intensity"] += gain / total
    return out


def group_family_shares(groups, shares, genes, columns, *, reference: str = "both", n_boot: int = 2000,
                        seed: int = 0) -> list[dict]:
    """Mean gain share per family for each group, and its difference from ``reference``.

    ``shares`` is an (n_alleles, F) matrix of per-allele mean classifier gain
    shares (``family_shares``) with ``columns`` names. Intervals: gene bootstrap
    95% (whole genes resampled; group means are ratios of resampled sums).
    """
    groups = np.asarray(groups, dtype=object)
    shares = np.asarray(shares, dtype=float)
    if shares.shape != (len(groups), len(columns)) or len(genes) != len(groups):
        raise ValueError("Groups, shares and genes must align")
    if not np.isfinite(shares).all():
        raise ValueError("Shares must be finite")
    names, codes, _ = gene_codes(genes)
    weights = gene_bootstrap_counts(len(names), n_boot, np.random.default_rng(seed))[:, codes].astype(float)

    def boot_means(mask):
        m = mask.astype(float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (weights * m) @ shares / (weights @ m)[:, None]

    ref_mask = groups == reference
    ref_boot = boot_means(ref_mask)
    rows = []
    for group in [g for g in dict.fromkeys(groups.tolist())]:
        mask = groups == group
        boot = boot_means(mask)
        for j, column in enumerate(columns):
            row = {"group": group, "family": column, "n": int(mask.sum()), "mean_share": float(shares[mask, j].mean())}
            with np.errstate(invalid="ignore"):
                row["lo"], row["hi"] = (float(v) for v in np.nanpercentile(boot[:, j], [2.5, 97.5]))
                if group != reference and ref_mask.any():
                    diff = boot[:, j] - ref_boot[:, j]
                    row[f"diff_vs_{reference}"] = row["mean_share"] - float(shares[ref_mask, j].mean())
                    row["diff_lo"], row["diff_hi"] = (float(v) for v in np.nanpercentile(diff, [2.5, 97.5]))
            rows.append(row)
    return rows


def _bool(values, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.dtype != bool:
        if array.dtype == object or not np.isin(array, [0, 1]).all():
            raise ValueError(f"{name} must be boolean")
        array = array.astype(bool)
    return array


def _check(gfp_hit, all_hit, genes=None):
    gfp_hit, all_hit = _bool(gfp_hit, "gfp_hit"), _bool(all_hit, "all_hit")
    if len(gfp_hit) != len(all_hit) or not len(gfp_hit):
        raise ValueError("GFP and ALL hits must be aligned and nonempty")
    if genes is not None and len(genes) != len(gfp_hit):
        raise ValueError("One gene per allele is required")
    return gfp_hit, all_hit


def _from_counts(both, gfp_only, all_only, neither):
    """Overlap statistics from (possibly weighted, possibly vector) 2x2 counts."""
    both, gfp_only, all_only, neither = (np.asarray(x, dtype=float) for x in (both, gfp_only, all_only, neither))
    n = both + gfp_only + all_only + neither
    gfp, alls = both + gfp_only, both + all_only
    with np.errstate(invalid="ignore", divide="ignore"):
        observed = (both + neither) / n
        expected = (gfp * alls + (n - gfp) * (n - alls)) / n ** 2
        kappa = np.where(expected < 1, (observed - expected) / (1 - expected), np.nan)
        return {
            "gfp_rate": gfp / n, "all_rate": alls / n, "rate_difference": (gfp - alls) / n,
            "jaccard": np.where(gfp + alls - both > 0, both / (gfp + alls - both), np.nan),
            "kappa": kappa,
            "all_hits_in_gfp": np.where(alls > 0, both / alls, np.nan),
            "gfp_hits_in_all": np.where(gfp > 0, both / gfp, np.nan),
        }


def assign_groups(gfp_hit, all_hit) -> np.ndarray:
    """``both`` / ``gfp_only`` / ``all_only`` / ``neither`` per allele."""
    gfp_hit, all_hit = _check(gfp_hit, all_hit)
    return np.select([gfp_hit & all_hit, gfp_hit & ~all_hit, ~gfp_hit & all_hit],
                     ["both", "gfp_only", "all_only"], "neither").astype(object)


def mcnemar_exact(gfp_only: int, all_only: int) -> float:
    """Two-sided exact McNemar p (binomial on the discordant pairs); 1 if none."""
    discordant = int(gfp_only) + int(all_only)
    return 1.0 if discordant == 0 else float(binomtest(int(gfp_only), discordant, .5).pvalue)


def overlap_stats(gfp_hit, all_hit, gfp_score=None, all_score=None) -> dict:
    """2x2 table, agreement statistics and the score Spearman of one GFP/ALL pair."""
    gfp_hit, all_hit = _check(gfp_hit, all_hit)
    counts = {"n": len(gfp_hit), "n_both": int((gfp_hit & all_hit).sum()),
              "n_gfp_only": int((gfp_hit & ~all_hit).sum()), "n_all_only": int((~gfp_hit & all_hit).sum()),
              "n_neither": int((~gfp_hit & ~all_hit).sum())}
    stats = {k: float(v) for k, v in _from_counts(counts["n_both"], counts["n_gfp_only"],
                                                   counts["n_all_only"], counts["n_neither"]).items()}
    out = counts | {"n_gfp_hits": counts["n_both"] + counts["n_gfp_only"],
                    "n_all_hits": counts["n_both"] + counts["n_all_only"]} | stats
    out["mcnemar_p"] = mcnemar_exact(counts["n_gfp_only"], counts["n_all_only"])
    if gfp_score is not None and all_score is not None:
        gfp_score, all_score = np.asarray(gfp_score, float), np.asarray(all_score, float)
        if gfp_score.shape != gfp_hit.shape or all_score.shape != gfp_hit.shape:
            raise ValueError("Scores must align with hits")
        if not (np.isfinite(gfp_score).all() and np.isfinite(all_score).all()):
            raise ValueError("Scores must be finite")
        result = spearmanr(gfp_score, all_score)
        out["spearman"], out["spearman_p"] = float(result.statistic), float(result.pvalue)
    return out


def _weighted_spearman(x, y, weights):
    """Spearman of the bootstrap sample where allele i appears ``weights[i]`` times."""
    keep = weights > 0
    index = np.repeat(np.flatnonzero(keep), weights[keep].astype(int))
    xs, ys = x[index], y[index]
    if np.ptp(xs) == 0 or np.ptp(ys) == 0:
        return np.nan
    return spearmanr(xs, ys).statistic


def overlap_bootstrap(gfp_hit, all_hit, genes, gfp_score=None, all_score=None, *,
                      n_boot: int = 2000, seed: int = 0) -> dict:
    """Gene-bootstrap 95% intervals: ``{metric: (lo, hi)}`` and the bootstrap draws."""
    gfp_hit, all_hit = _check(gfp_hit, all_hit, genes)
    names, codes, _ = gene_codes(genes)
    boot = gene_bootstrap_counts(len(names), n_boot, np.random.default_rng(seed))
    weights = boot[:, codes].astype(float)
    cells = [(gfp_hit & all_hit), (gfp_hit & ~all_hit), (~gfp_hit & all_hit), (~gfp_hit & ~all_hit)]
    draws = _from_counts(*(weights @ c.astype(float) for c in cells))
    if gfp_score is not None and all_score is not None:
        x, y = np.asarray(gfp_score, float), np.asarray(all_score, float)
        draws["spearman"] = np.array([_weighted_spearman(x, y, w) for w in weights])
    out = {}
    for metric, values in draws.items():
        with np.errstate(invalid="ignore"):
            lo, hi = np.nanpercentile(values, [2.5, 97.5])
        out[metric] = (float(lo), float(hi))
    return {"intervals": out, "draws": draws}


def _share_interval(member, y, labelled, weights):
    """Gene-bootstrap interval of the P/LP share among labelled members."""
    m = (member & labelled).astype(float)
    pos = weights @ (m * np.nan_to_num(y))
    tot = weights @ m
    with np.errstate(invalid="ignore", divide="ignore"):
        draws = np.where(tot > 0, pos / tot, np.nan)
    if np.isfinite(draws).sum() < 20:
        return np.nan, np.nan, draws
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(lo), float(hi), draws


def membership(groups, gfp_hit, all_hit) -> dict[str, np.ndarray]:
    """Boolean member masks of the four groups plus the two hit sets."""
    groups = np.asarray(groups, dtype=object)
    out = {g: groups == g for g in GROUPS}
    out["gfp_hit"], out["all_hit"] = _check(gfp_hit, all_hit)
    return out


def group_enrichment(gfp_hit, all_hit, genes, clinvar=None, labels: dict | None = None, *,
                     n_boot: int = 2000, n_perm: int = 2000, seed: int = 0) -> list[dict]:
    """One row per group (``GROUPS`` + ``HIT_SETS`` + ``all``).

    ``clinvar`` is 1 (P/LP), 0 (B/LB) or NaN (other/unlabelled) per allele. The
    within-gene test is ``gene_balanced.within_gene_agreement`` with group
    membership as the hit call: Mantel-Haenszel odds ratio of P/LP for members vs
    non-members within gene, and the one-sided (greater) permutation p of the
    within-gene P/LP member count, labels permuted within gene. ``labels`` maps a
    label name (e.g. ``L0_author``) to a 1/0/NaN array; positives are counted.
    """
    gfp_hit, all_hit = _check(gfp_hit, all_hit, genes)
    genes = np.asarray(genes, dtype=object)
    groups = assign_groups(gfp_hit, all_hit)
    members = membership(groups, gfp_hit, all_hit) | {"all": np.ones(len(groups), bool)}
    names, codes, _ = gene_codes(genes)
    weights = gene_bootstrap_counts(len(names), n_boot, np.random.default_rng(seed))[:, codes].astype(float)
    y = None if clinvar is None else np.asarray(clinvar, dtype=float)
    if y is not None:
        if y.shape != gfp_hit.shape or not np.isin(y[np.isfinite(y)], [0, 1]).all():
            raise ValueError("ClinVar labels must be 1, 0 or NaN per allele")
        labelled = np.isfinite(y)
        order = list(members)
        within = {}
        if labelled.sum() >= 2:
            matrix = np.column_stack([members[g][labelled] for g in order]).astype(float)
            result = within_gene_agreement(y[labelled].astype(int), matrix, matrix, genes[labelled],
                                           n_perm=n_perm, seed=seed)
            within = {g: {k: (result[k][i] if np.ndim(result[k]) else result[k])
                          for k in ("MH_OR", "within_TP", "within_TP_expected", "within_TP_perm_p")}
                      for i, g in enumerate(order)} | {"informative_genes": result["informative_genes"]}
    rows = []
    for group, mask in members.items():
        row = {"group": group, "n": int(mask.sum())}
        if mask.any():
            summary = imbalance_summary(genes[mask], top=1)
            row |= {"n_genes": summary["n_genes"], "effective_n_genes": summary["effective_n_genes"],
                    "max_per_gene": summary["max_per_gene"], "top_gene": summary["top1_genes"],
                    "top_gene_share": summary["top1_share"], "gini_alleles_per_gene": summary["gini_alleles_per_gene"],
                    "top5_gene_share": imbalance_summary(genes[mask], top=5)["top5_share"]}
        else:
            row |= {"n_genes": 0}
        if y is not None:
            lab = mask & labelled
            n_lab, n_p = int(lab.sum()), int(np.nansum(y[lab]))
            lo, hi, _ = _share_interval(mask, y, labelled, weights)
            row |= {"clinvar_labelled": n_lab, "clinvar_plp": n_p, "clinvar_blb": n_lab - n_p,
                    "plp_share": n_p / n_lab if n_lab else np.nan, "plp_share_lo": lo, "plp_share_hi": hi}
            if group != "all" and within:
                stats = within[group]
                row |= {"within_MH_OR": float(stats["MH_OR"]), "within_plp_members": float(stats["within_TP"]),
                        "within_plp_expected": float(stats["within_TP_expected"]),
                        "within_perm_p_greater": float(stats["within_TP_perm_p"]),
                        "within_informative_genes": within["informative_genes"]}
        for name, values in (labels or {}).items():
            values = np.asarray(values, dtype=float)
            if values.shape != gfp_hit.shape:
                raise ValueError(f"Label {name} must align with alleles")
            known = mask & np.isfinite(values)
            row[f"{name}_labelled"] = int(known.sum())
            row[f"{name}_positives"] = int(np.nansum(values[known]))
        rows.append(row)
    return rows


def group_contrast(gfp_hit, all_hit, genes, clinvar, *, n_boot: int = 2000, n_perm: int = 2000,
                   seed: int = 0, min_labelled: int = 5) -> dict:
    """GFP-only vs ALL-only ClinVar P/LP share on the labelled discordant alleles.

    Pooled: share difference (GFP-only minus ALL-only) with a gene-bootstrap 95%
    interval and a two-sided Fisher exact p. Within gene: ``within_gene_agreement``
    restricted to discordant alleles, membership in GFP-only as the hit call, so
    the Mantel-Haenszel OR > 1 means GFP-only alleles are more often P/LP than
    ALL-only alleles of the same gene; one-sided permutation p in each direction.
    The bootstrap interval needs ``min_labelled`` labelled alleles in each group.
    """
    gfp_hit, all_hit = _check(gfp_hit, all_hit, genes)
    genes = np.asarray(genes, dtype=object)
    y = np.asarray(clinvar, dtype=float)
    labelled = np.isfinite(y)
    g_only, a_only = gfp_hit & ~all_hit & labelled, ~gfp_hit & all_hit & labelled
    n_g, n_a = int(g_only.sum()), int(a_only.sum())
    p_g, p_a = int(y[g_only].sum()), int(y[a_only].sum())
    out = {"gfp_only_labelled": n_g, "gfp_only_plp": p_g, "all_only_labelled": n_a, "all_only_plp": p_a,
           "gfp_only_plp_share": p_g / n_g if n_g else np.nan, "all_only_plp_share": p_a / n_a if n_a else np.nan}
    out["plp_share_difference"] = out["gfp_only_plp_share"] - out["all_only_plp_share"]
    out["fisher_p"] = (float(fisher_exact([[p_g, n_g - p_g], [p_a, n_a - p_a]]).pvalue)
                       if n_g and n_a else np.nan)
    names, codes, _ = gene_codes(genes)
    weights = gene_bootstrap_counts(len(names), n_boot, np.random.default_rng(seed))[:, codes].astype(float)
    *_, draws_g = _share_interval(g_only, y, labelled, weights)
    *_, draws_a = _share_interval(a_only, y, labelled, weights)
    difference = draws_g - draws_a
    if min(n_g, n_a) >= min_labelled and np.isfinite(difference).sum() >= 20:
        out["plp_share_difference_lo"], out["plp_share_difference_hi"] = (
            float(v) for v in np.nanpercentile(difference, [2.5, 97.5]))
    else:
        out["plp_share_difference_lo"] = out["plp_share_difference_hi"] = np.nan
    discordant = g_only | a_only
    if n_g and n_a:
        member = np.column_stack([g_only[discordant], a_only[discordant]]).astype(float)
        result = within_gene_agreement(y[discordant].astype(int), member, member, genes[discordant],
                                       n_perm=n_perm, seed=seed)
        out |= {"within_informative_genes": result["informative_genes"],
                "within_informative_alleles": result["informative_alleles"],
                "within_MH_OR_gfp_only": float(result["MH_OR"][0]),
                "within_perm_p_gfp_only_greater": float(result["within_TP_perm_p"][0]),
                "within_perm_p_all_only_greater": float(result["within_TP_perm_p"][1])}
    return out
