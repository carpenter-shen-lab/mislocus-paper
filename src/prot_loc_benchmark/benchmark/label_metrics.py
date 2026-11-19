"""Variant-level agreement between scores/hit calls and external localization labels.

Rank metrics (AUROC, AP) and hit-call metrics (precision, recall, specificity, F1)
with confidence intervals from a gene-clustered bootstrap: whole genes are
resampled, because variants of one gene are not independent.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score


def _gene_bootstrap(groups: np.ndarray, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    genes = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in genes}
    for _ in range(n_boot):
        yield np.concatenate([index[g] for g in rng.choice(genes, size=len(genes), replace=True)])


def _ci(values: list[float]) -> tuple[float | None, float | None]:
    v = [x for x in values if x is not None and np.isfinite(x)]
    if len(v) < 20:
        return None, None
    lo, hi = np.percentile(v, [2.5, 97.5])
    return float(lo), float(hi)


def rank_metrics(y, score, groups, *, n_boot: int = 2000, n_perm: int = 2000, seed: int = 0) -> dict:
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    groups = np.asarray(groups)
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    out = {"n": len(y), "n_pos": n_pos, "n_neg": n_neg, "n_genes": len(np.unique(groups)),
           "n_pos_genes": len(np.unique(groups[y == 1])), "prevalence": n_pos / len(y) if len(y) else None}
    if n_pos < 2 or n_neg < 2:
        return out | {"estimable": False}
    auc, ap = roc_auc_score(y, score), average_precision_score(y, score)
    aucs, aps = [], []
    for ii in _gene_bootstrap(groups, n_boot, seed):
        yy = y[ii]
        if 0 < yy.sum() < len(yy):
            aucs.append(roc_auc_score(yy, score[ii]))
            aps.append(average_precision_score(yy, score[ii]))
    rng = np.random.default_rng(seed + 1)
    perm = [roc_auc_score(rng.permutation(y), score) for _ in range(n_perm)]
    mwu = mannwhitneyu(score[y == 1], score[y == 0], alternative="two-sided")
    return out | {"estimable": True, "AUROC": auc, "AUROC_lo": _ci(aucs)[0], "AUROC_hi": _ci(aucs)[1],
                  "AP": ap, "AP_lo": _ci(aps)[0], "AP_hi": _ci(aps)[1],
                  "AUROC_perm_p": (1 + sum(p >= auc for p in perm)) / (1 + n_perm),
                  "MWU_p": float(mwu.pvalue)}


def _confusion(y, hit):
    tp = int((hit & (y == 1)).sum()); fp = int((hit & (y == 0)).sum())
    fn = int((~hit & (y == 1)).sum()); tn = int((~hit & (y == 0)).sum())
    return tp, fp, fn, tn


def _rates(tp, fp, fn, tn):
    return {"precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "specificity": tn / (tn + fp) if tn + fp else None,
            "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def hit_metrics(y, hit, groups, *, n_boot: int = 2000, seed: int = 0) -> dict:
    y = np.asarray(y, dtype=int)
    hit = np.asarray(hit, dtype=bool)
    groups = np.asarray(groups)
    tp, fp, fn, tn = _confusion(y, hit)
    out = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "n_hits": int(hit.sum())} | _rates(tp, fp, fn, tn)
    boots = {k: [] for k in ["precision", "recall", "specificity", "F1"]}
    for ii in _gene_bootstrap(groups, n_boot, seed):
        r = _rates(*_confusion(y[ii], hit[ii]))
        for k in boots:
            boots[k].append(r[k])
    for k, v in boots.items():
        out[k + "_lo"], out[k + "_hi"] = _ci(v)
    return out


def benjamini_hochberg(p: list[float | None]) -> list[float | None]:
    idx = [i for i, v in enumerate(p) if v is not None and np.isfinite(v)]
    q = [None] * len(p)
    if not idx:
        return q
    vals = np.array([p[i] for i in idx])
    order = np.argsort(vals)
    running = 1.0
    adj = np.empty(len(vals))
    for rank in range(len(vals) - 1, -1, -1):
        running = min(running, vals[order[rank]] * len(vals) / (rank + 1))
        adj[order[rank]] = running
    for j, i in enumerate(idx):
        q[i] = float(adj[j])
    return q


def label_metrics_table(allele_summary: pd.DataFrame, labels: pd.DataFrame, tiers: list[str], task: str,
                        *, n_boot: int = 2000, n_perm: int = 2000, seed: int = 0) -> pd.DataFrame:
    """One row per (setting, cohort, tier). ``allele_summary`` is a hit-cohort report table."""
    rows = []
    lab = labels.set_index("allele")
    for (rep, ch, cohort), g in allele_summary.groupby(["representation", "channel", "cohort"], sort=True):
        g = g.drop_duplicates("allele").set_index("allele")
        for tier in tiers:
            j = g.join(lab[[tier, "gene"]], how="inner").dropna(subset=[tier, "mean_score"])
            y, groups = j[tier].astype(int).to_numpy(), j["gene"].to_numpy()
            row = {"task": task, "representation": rep, "channel": ch, "cohort": cohort, "tier": tier}
            row |= rank_metrics(y, j.mean_score.to_numpy(), groups, n_boot=n_boot, n_perm=n_perm, seed=seed)
            row |= hit_metrics(y, j.hit.astype(bool).to_numpy(), groups, n_boot=n_boot, seed=seed)
            row["positive_alleles"] = ";".join(sorted(j.index[y == 1]))
            row["positive_hits"] = ";".join(sorted(j.index[(y == 1) & j.hit.astype(bool).to_numpy()]))
            rows.append(row)
    out = pd.DataFrame(rows)
    out["MWU_q"] = None
    for _, idx in out.groupby(["cohort", "tier"]).groups.items():
        out.loc[idx, "MWU_q"] = benjamini_hochberg([out.at[i, "MWU_p"] if "MWU_p" in out and pd.notna(out.at[i, "MWU_p"]) else None for i in idx])
    return out
