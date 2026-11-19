"""Control false-positive rates of aggregated replicate hit rules and their recalibration.

The native protocol calibrates every batch separately: a variant is a batch hit
when its score exceeds the 95th percentile of that batch's NC/PC control scores
(XGB: nearest-rank p95 of control classifier AUROCs; PA: linear p95 of
normalized leave-one-well-out control scores plus the BH gate). Replicate
batches are then aggregated (`benchmark.hits.hit_cohorts`): ANY needs a hit in
either batch of a complete biological pair, ALL in every retained batch.

Control units are well-vs-well null comparisons on platemap positions that are
repeated in both batches of a biological pair (B7A1R1_P1 <-> B8A1R2_P1, ...), so
the same unit can be followed through both replicate batches exactly like a
variant. This module measures how often those null units become hits under the
aggregated rules, and searches the one per-batch percentile ``q`` (thresholds
remain batch-specific quantiles of each batch's own controls) at which the
aggregated control hit rate is at most ``alpha``. Variant calls are then
recomputed with the existing cohort logic, so the denominators and pair
filters are those of the reported hit-rate table.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl

from prot_loc_benchmark.benchmark.hits import SETTING, hit_cohorts
from prot_loc_benchmark.config import BIOREP_PAIRS

RULES = ("any", "all")
# Which aggregated rule a recalibration targets, per variant cohort.
COHORT_RULE = {"any_available": "any", "complete_pair_any": "any", "complete_pair_all": "all"}
NATIVE = {
    "xgb": dict(identity="pair_id", prefix="ctrl", score="auroc", threshold="null_threshold",
                method="nearest", n_wells=2),
    "pa": dict(identity="pair_id", prefix="loo", score="mAP_vs_ref_norm", threshold="null_threshold_p95",
               method="linear", n_wells=1),
}
DEFAULT_GRID = tuple(round(0.5 + i * 0.0005, 4) for i in range(1001))


def _pair_map(biorep_pairs: dict[str, tuple[str, str]]) -> dict[str, str]:
    mapping = {}
    for pair, batches in biorep_pairs.items():
        if len(batches) != 2 or len(set(batches)) != 2 or set(batches) & mapping.keys():
            raise ValueError("Biological pairs must contain two distinct, non-overlapping batches")
        mapping.update(dict.fromkeys(batches, pair))
    return mapping


def gene_of(allele: pl.Expr) -> pl.Expr:
    """Gene symbol of a released allele/control identity (text before the first '_')."""
    return allele.str.split("_").list.first()


def control_units(controls: pl.DataFrame | list[pl.DataFrame], task: str,
                  biorep_pairs: dict[str, tuple[str, str]] = BIOREP_PAIRS, *,
                  max_imbalance: float | None = None) -> pl.DataFrame:
    """One row per control unit, setting and batch with its native null score.

    XGB identities are ``ctrl__{allele}__{platemap}__{well}__{well}`` (one T4
    classifier per unit in the native protocol); PA identities are
    ``loo__{allele}__{platemap}__{well}``. ``unit`` keys a comparison across the
    two batches of a pair by allele, platemap position (``P<n>``) and wells.
    ``gate`` is the PA BH requirement (corrected p < 0.05), always true for XGB.
    ``category`` (NC/PC) is kept so that callers can form an NC-only null.
    ``max_imbalance`` optionally drops XGB control classifiers that variant
    aggregation would drop (training imbalance above the cap); the native
    thresholds use every finite control classifier, so it is a sensitivity only.
    """
    if task not in NATIVE:
        raise ValueError("task must be xgb or pa")
    spec = NATIVE[task]
    tables = [controls] if isinstance(controls, pl.DataFrame) else list(controls)
    if not tables:
        raise ValueError("Provide at least one control table")
    required = {*SETTING, "batch", "category", spec["identity"], spec["score"]}
    required |= {"imbalance_ratio"} if task == "xgb" else {"corrected_p_value_vs_ref"}
    for frame in tables:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Missing control columns: {sorted(missing)}")
    if max_imbalance is not None and task != "xgb":
        raise ValueError("The imbalance filter only applies to XGB controls")
    # PA copairs per-anchor p-values are kept (optional) for combined-test rules.
    rows = pl.concat([frame.select(
        *sorted(required),
        (pl.col("p_value_vs_ref") if "p_value_vs_ref" in frame.columns else pl.lit(None)).cast(pl.Float64).alias("p_copairs"),
    ) for frame in tables], how="vertical_relaxed")
    pair_map = _pair_map(biorep_pairs)
    if not set(rows["batch"]) <= pair_map.keys():
        raise ValueError("Controls contain batches outside the declared biological pairs")
    parts = pl.col(spec["identity"]).str.split("__")
    n_parts = 3 + spec["n_wells"]
    bad = rows.filter((parts.list.len() != n_parts) | (parts.list.first() != spec["prefix"])
                      | parts.list.get(2, null_on_oob=True).str.extract(r"(P\d+)").is_null())
    if bad.height:
        raise ValueError(f"Unrecognised control identities: {bad[spec['identity']].head(3).to_list()}")
    wells = pl.concat_str([parts.list.get(3 + i) for i in range(spec["n_wells"])], separator="+")
    rows = rows.with_columns(
        control_allele=parts.list.get(1),
        pair_name=pl.col("batch").replace_strict(pair_map, return_dtype=pl.String),
        position=parts.list.get(2).str.extract(r"(P\d+)"),
        wells=wells,
        score=pl.col(spec["score"]).cast(pl.Float64),
    ).with_columns(
        unit=pl.concat_str("pair_name", "control_allele", "position", "wells", separator="|"),
        gene=gene_of(pl.col("control_allele")),
    )
    if task == "pa":
        p = pl.col("corrected_p_value_vs_ref").cast(pl.Float64)
        if rows.filter(~(p.is_finite() & p.is_between(0, 1)).fill_null(False) & pl.col("score").is_finite()).height:
            raise ValueError("PA controls need valid corrected p-values")
        rows = rows.with_columns(gate=p < .05)
    else:
        rows = rows.with_columns(gate=pl.lit(True))
        if max_imbalance is not None:
            rows = rows.filter(pl.col("imbalance_ratio") <= max_imbalance)
    rows = rows.filter(pl.col("score").is_finite())
    if task == "xgb" and not rows["score"].is_between(0, 1).all():
        raise ValueError("XGB control AUROCs must be in [0, 1]")
    if rows.select(*SETTING, "batch", "unit").is_duplicated().any():
        raise ValueError("A control unit has more than one score in one batch")
    return rows.select(*SETTING, "batch", "pair_name", "unit", "gene", "control_allele", "category", "score",
                       "gate", "p_copairs").sort(
        *SETTING, "batch", "unit")


def batch_thresholds(units: pl.DataFrame, task: str, q: float | list[float]) -> pl.DataFrame:
    """Per setting/batch threshold at percentile(s) ``q`` using the native quantile method."""
    method = NATIVE[task]["method"]
    qs = [q] if isinstance(q, (int, float)) else list(q)
    if not qs or any(not 0 <= value <= 1 for value in qs):
        raise ValueError("Percentiles must be in [0, 1]")
    return pl.concat([
        units.group_by(*SETTING, "batch").agg(threshold=pl.col("score").quantile(value, method)).with_columns(
            q=pl.lit(float(value)))
        for value in qs
    ]).sort("q", *SETTING, "batch")


def complete_units(units: pl.DataFrame, settings: list[tuple[str, str]], *, shared: bool = True) -> pl.DataFrame:
    """Units scored in both batches of their pair (and, if shared, in every setting).

    This mirrors the variant ``complete_pair_*`` cohorts, whose alleles need
    finite support in both batches and in every declared setting.
    """
    selected = pl.DataFrame(settings, schema=SETTING, orient="row")
    rows = units.join(selected, on=SETTING, how="semi")
    rows = rows.filter(pl.col("batch").n_unique().over(*SETTING, "unit") == 2)
    if shared:
        rows = rows.filter(pl.struct(SETTING).n_unique().over("unit") == len(settings))
    return rows


def _rule_hits(hits: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    return hits.group_by(*by, "unit").agg(any=pl.col("hit").any(), all=pl.col("hit").all())


def control_rates(units: pl.DataFrame, thresholds: pl.DataFrame, settings: list[tuple[str, str]], *,
                  shared: bool = True) -> pl.DataFrame:
    """Control hit rates per batch, per pair and pooled under the ANY/ALL rules.

    ``thresholds`` has one row per setting/batch (optionally with a ``q``
    column). Scopes: ``batch`` (every scored unit of a batch: the native
    calibration population), ``batch_complete`` (units in the complete-pair
    set), ``pair_any``/``pair_all`` per pair, and ``any``/``all`` pooled over
    pairs (the aggregated rules).
    """
    by = ["q"] if "q" in thresholds.columns else []
    selected = pl.DataFrame(settings, schema=SETTING, orient="row")
    scored = units.join(selected, on=SETTING, how="semi").join(thresholds, on=[*SETTING, "batch"], how="inner")
    scored = scored.with_columns(hit=(pl.col("score") > pl.col("threshold")) & pl.col("gate"))
    complete = scored.join(complete_units(units, settings, shared=shared).select(*SETTING, "batch", "unit"),
                           on=[*SETTING, "batch", "unit"], how="semi")
    out = [
        scored.group_by(*by, *SETTING, "pair_name", "batch").agg(n_units=pl.len(), n_hits=pl.col("hit").sum())
        .with_columns(scope=pl.lit("batch"), group=pl.col("batch")),
        complete.group_by(*by, *SETTING, "pair_name", "batch").agg(n_units=pl.len(), n_hits=pl.col("hit").sum())
        .with_columns(scope=pl.lit("batch_complete"), group=pl.col("batch")),
    ]
    units_rule = _rule_hits(complete, [*by, *SETTING, "pair_name"])
    for rule in RULES:
        out.append(units_rule.group_by(*by, *SETTING, "pair_name").agg(
            n_units=pl.len(), n_hits=pl.col(rule).sum()).with_columns(
            scope=pl.lit("pair_" + rule), group=pl.col("pair_name")))
        out.append(units_rule.group_by(*by, *SETTING).agg(n_units=pl.len(), n_hits=pl.col(rule).sum()).with_columns(
            scope=pl.lit(rule), group=pl.lit("pooled"), pair_name=pl.lit("pooled")))
    columns = [*by, *SETTING, "scope", "pair_name", "group", "n_units", "n_hits"]
    return pl.concat([frame.select(columns) for frame in out], how="vertical_relaxed").with_columns(
        n_hits=pl.col("n_hits").cast(pl.Int64), n_units=pl.col("n_units").cast(pl.Int64),
    ).with_columns(rate=pl.when(pl.col("n_units") > 0).then(pl.col("n_hits") / pl.col("n_units"))).sort(
        *by, *SETTING, "scope", "group")


def independence_prediction(rates: pl.DataFrame) -> pl.DataFrame:
    """Aggregated rates predicted from per-batch complete-set rates if batches were independent.

    Per pair: ANY = 1-(1-p1)(1-p2), ALL = p1*p2; pooled with pair unit weights.
    """
    by = ["q"] if "q" in rates.columns else []
    per_batch = rates.filter(pl.col("scope") == "batch_complete")
    pairs = rates.filter(pl.col("scope") == "pair_any").select(*by, *SETTING, "pair_name",
                                                                pl.col("n_units").alias("pair_units"))
    return per_batch.group_by(*by, *SETTING, "pair_name").agg(
        p_none=(1 - pl.col("rate")).product(), p_all=pl.col("rate").product()).join(
        pairs, on=[*by, *SETTING, "pair_name"]).group_by(*by, *SETTING).agg(
        any_independent=((1 - pl.col("p_none")) * pl.col("pair_units")).sum() / pl.col("pair_units").sum(),
        all_independent=(pl.col("p_all") * pl.col("pair_units")).sum() / pl.col("pair_units").sum(),
    ).sort(*by, *SETTING)


def analytic_percentile(rule: str, alpha: float = .05) -> float:
    """Per-batch percentile giving aggregated rate ``alpha`` for two independent batches."""
    if rule == "any":
        return math.sqrt(1 - alpha)  # 1-(1-a)^2 = alpha
    if rule == "all":
        return 1 - math.sqrt(alpha)  # a^2 = alpha
    raise ValueError("rule must be any or all")


def calibrate_percentile(units: pl.DataFrame, task: str, settings: list[tuple[str, str]], rule: str, *,
                         alpha: float = .05, grid: tuple[float, ...] = DEFAULT_GRID,
                         shared: bool = True) -> pl.DataFrame:
    """Smallest grid percentile whose aggregated control hit rate is <= alpha, per setting.

    Thresholds are quantiles of each batch's ``units`` (all scored controls of
    the batch, as natively); the rate is evaluated on their complete-pair
    (and, if shared, all-setting) units. The rate is monotone
    non-increasing in q, so the smallest admissible q is the most permissive
    threshold that still controls the aggregated rate. ``at_floor`` marks a
    setting whose rate stays below alpha at the lowest grid value.
    """
    if rule not in RULES:
        raise ValueError("rule must be any or all")
    if not 0 < alpha < 1 or not grid or list(grid) != sorted(set(grid)):
        raise ValueError("Use 0 < alpha < 1 and an increasing percentile grid")
    rates = control_rates(units, batch_thresholds(units, task, list(grid)), settings, shared=shared)
    rates = rates.filter((pl.col("scope") == rule) & (pl.col("n_units") > 0))
    chosen = rates.filter(pl.col("rate") <= alpha).group_by(SETTING).agg(pl.col("q").min())
    result = chosen.join(rates, on=[*SETTING, "q"]).select(
        *SETTING, "q", pl.col("n_units").alias("calibration_units"), pl.col("n_hits").alias("calibration_hits"),
        pl.col("rate").alias("calibration_rate"),
    ).with_columns(rule=pl.lit(rule), at_floor=pl.col("q") <= min(grid))
    if result.height != len(settings):
        missing = set(settings) - set(result.select(SETTING).iter_rows())
        raise ValueError(f"No admissible percentile for {sorted(missing)}")
    return result.sort(SETTING)


def leave_one_gene_out(units: pl.DataFrame, task: str, settings: list[tuple[str, str]], rule: str, *,
                       alpha: float = .05, grid: tuple[float, ...] = DEFAULT_GRID,
                       shared: bool = True) -> pl.DataFrame:
    """Calibrate q without one control gene, then score that gene's units with the fold thresholds.

    Each fold's thresholds are batch quantiles of the remaining genes'
    controls. Returns one row per setting and held-out gene; pooled held-out
    hits/units give an out-of-sample aggregated control hit rate.
    """
    out = []
    for gene in sorted(set(units["gene"])):
        train = units.filter(pl.col("gene") != gene)
        fold = calibrate_percentile(train, task, settings, rule, alpha=alpha, grid=grid, shared=shared)
        thresholds = pl.concat([
            batch_thresholds(train.join(pl.DataFrame([s], schema=SETTING, orient="row"), on=SETTING, how="semi"),
                             task, q).drop("q")
            for s, q in zip(fold.select(SETTING).iter_rows(), fold["q"])
        ])
        # Held-out units are scored only if they belong to the complete(-shared) set of the full data.
        keep = complete_units(units, settings, shared=shared).filter(pl.col("gene") == gene)
        held = control_rates(keep, thresholds, settings, shared=False).filter(pl.col("scope") == rule)
        out.append(fold.select(*SETTING, "q").join(held.select(*SETTING, "n_units", "n_hits"), on=SETTING,
                                                    how="left").with_columns(
            held_out_gene=pl.lit(gene), rule=pl.lit(rule),
            n_units=pl.col("n_units").fill_null(0), n_hits=pl.col("n_hits").fill_null(0)))
    return pl.concat(out).sort(*SETTING, "held_out_gene")


def rethreshold_scores(scores: list[pl.DataFrame], task: str, thresholds: pl.DataFrame) -> list[pl.DataFrame]:
    """Replace native per-batch thresholds of variant score tables; drop now-stale producer flags."""
    column = NATIVE[task]["threshold"]
    out = []
    for frame in scores:
        joined = frame.drop(column, "is_hit", "reporting_hit", strict=False).join(
            thresholds.select(*SETTING, "batch", pl.col("threshold").alias(column)),
            on=[*SETTING, "batch"], how="left")
        if joined[column].null_count():
            raise ValueError("A variant score row has no recalibrated threshold for its setting/batch")
        out.append(joined)
    return out


def recalibrated_cohorts(scores: list[pl.DataFrame], task: str, settings: list[tuple[str, str]],
                         thresholds: pl.DataFrame, biorep_pairs: dict[str, tuple[str, str]] = BIOREP_PAIRS, *,
                         all_rule: str = "all_retained_batches") -> dict[str, pl.DataFrame]:
    """Variant cohorts (``hit_cohorts``) under replacement per-batch thresholds."""
    return hit_cohorts(rethreshold_scores(scores, task, thresholds), task, settings, biorep_pairs,
                       all_rule=all_rule)


def _rank_desc(values: np.ndarray) -> np.ndarray:
    """Competition ('min') ranks of the last axis, 1 = highest rate."""
    order = -values
    return (order[..., :, None] > order[..., None, :]).sum(-1) + 1


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Kendall tau-b along the last axis (vectorised over leading axes)."""
    dx = np.sign(x[..., :, None] - x[..., None, :])
    dy = np.sign(y[..., :, None] - y[..., None, :])
    upper = np.triu(np.ones(x.shape[-1:] * 2, dtype=bool), 1)
    s = (dx * dy)[..., upper].sum(-1)
    tx, ty = (dx != 0)[..., upper].sum(-1), (dy != 0)[..., upper].sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((tx > 0) & (ty > 0), s / np.sqrt(tx * ty), np.nan)


def gene_bootstrap(alleles: pl.DataFrame, settings: list[tuple[str, str]], *, n_boot: int = 2000, seed: int = 0,
                   top_k: tuple[int, ...] = (1, 3), level: float = .95,
                   comparisons: list[tuple[tuple[str, str], tuple[str, str]]] = ()) -> dict[str, pl.DataFrame]:
    """Gene-resampling CIs for hit rates, ranks, gaps to the best other setting and Kendall tau.

    ``alleles`` needs condition, cohort, representation, channel, allele and
    boolean hit. Genes (allele prefix) are resampled with replacement once per
    replicate and shared by every condition/cohort, so comparisons are paired.
    ``comparisons`` lists ((condition, cohort), (condition, cohort)) rankings
    to compare with Kendall tau-b over the declared settings.
    """
    selected = pl.DataFrame(settings, schema=SETTING, orient="row").with_row_index("setting_index")
    rows = alleles.join(selected, on=SETTING, how="inner").with_columns(gene=gene_of(pl.col("allele")))
    if rows["hit"].null_count():
        raise ValueError("Hit calls must be complete")
    genes = sorted(set(rows["gene"]))
    gene_index = {g: i for i, g in enumerate(genes)}
    groups = rows.select("condition", "cohort").unique().sort("condition", "cohort").rows()
    n_set, n_genes = len(settings), len(genes)
    hits = np.zeros((len(groups), n_set, n_genes))
    counts = np.zeros_like(hits)
    group_index = {g: i for i, g in enumerate(groups)}
    agg = rows.group_by("condition", "cohort", "setting_index", "gene").agg(n=pl.len(), h=pl.col("hit").sum())
    for c, k, s, g, n, h in agg.select("condition", "cohort", "setting_index", "gene", "n", "h").iter_rows():
        hits[group_index[(c, k)], s, gene_index[g]] = h
        counts[group_index[(c, k)], s, gene_index[g]] = n
    rng = np.random.default_rng(seed)
    weights = np.stack([np.bincount(rng.integers(0, n_genes, n_genes), minlength=n_genes) for _ in range(n_boot)])
    with np.errstate(invalid="ignore", divide="ignore"):
        point = hits.sum(-1) / counts.sum(-1)  # groups x settings
        boot = np.einsum("bg,ksg->bks", weights, hits) / np.einsum("bg,ksg->bks", weights, counts)
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    ranks, boot_ranks = _rank_desc(point), _rank_desc(np.nan_to_num(boot, nan=-1))
    diagonal = np.eye(n_set, dtype=bool)
    gap = point - np.where(diagonal, -np.inf, point[:, None, :]).max(-1)
    boot_gap = boot - np.where(diagonal, -np.inf, boot[:, :, None, :]).max(-1)
    records = []
    for (condition, cohort), k in group_index.items():
        for (model, channel), s in zip(settings, range(n_set)):
            record = dict(condition=condition, cohort=cohort, representation=model, channel=channel,
                          n_alleles=int(counts[k, s].sum()), n_hits=int(hits[k, s].sum()),
                          hit_rate=float(point[k, s]),
                          ci_low=float(np.nanquantile(boot[:, k, s], lo)),
                          ci_high=float(np.nanquantile(boot[:, k, s], hi)), rank=int(ranks[k, s]),
                          gap_to_best_other=float(gap[k, s]),
                          gap_ci_low=float(np.nanquantile(boot_gap[:, k, s], lo)),
                          gap_ci_high=float(np.nanquantile(boot_gap[:, k, s], hi)))
            for top in top_k:
                record[f"p_top{top}"] = float((boot_ranks[:, k, s] <= top).mean())
            records.append(record)
    tau_rows = []
    for left, right in comparisons:
        if left not in group_index or right not in group_index:
            raise ValueError(f"Unknown comparison {left} vs {right}")
        a, b = group_index[left], group_index[right]
        values = kendall_tau_b(boot[:, a], boot[:, b])
        tau_rows.append(dict(left_condition=left[0], left_cohort=left[1], right_condition=right[0],
                             right_cohort=right[1], tau_b=float(kendall_tau_b(point[a], point[b])),
                             tau_boot_median=float(np.nanmedian(values)),
                             tau_ci_low=float(np.nanquantile(values, lo)),
                             tau_ci_high=float(np.nanquantile(values, hi)),
                             top1_agreement=float((boot_ranks[:, a].argmin(-1) == boot_ranks[:, b].argmin(-1)).mean()),
                             n_boot=n_boot))
    # Undefined statistics (e.g. tau of an all-tied ranking) are stored as nulls, not NaN.
    return {"hit_rates": pl.DataFrame(records).fill_nan(None).sort("condition", "cohort", "rank"),
            "ranking": pl.DataFrame(tau_rows, schema={"left_condition": pl.String, "left_cohort": pl.String,
                                                      "right_condition": pl.String, "right_cohort": pl.String,
                                                      "tau_b": pl.Float64, "tau_boot_median": pl.Float64, "tau_ci_low": pl.Float64,
                                                      "tau_ci_high": pl.Float64, "top1_agreement": pl.Float64,
                                                      "n_boot": pl.Int64}).fill_nan(None),
            "genes": pl.DataFrame({"gene": genes})}
