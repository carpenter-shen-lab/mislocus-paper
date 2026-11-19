"""Family-wise fixes of the lenient any-batch hit rule (issue #6 follow-up).

Pre-declared in ``configs/analysis/any_rule_fixes.json``; nothing here is tuned.

* Sidak (primary): an allele scored in k batches is a hit if any batch passes
  its per-batch threshold at percentile q_k = (1 - alpha)^(1/k) of that batch's
  controls (native quantile methods; PA keeps its per-batch BH gate).
* Combined test (sensitivity): per batch, an empirical control p-value
  p_b = (1 + #controls >= s) / (n + 1); Fisher (or Stouffer) combination over the
  allele's k batches, hit if p < alpha. PA additionally combines its copairs
  p-values the same way and requires BH q < alpha across alleles of a setting.

Rows passed to the rule functions have one row per setting, cohort, identity
(``id``: allele or control unit) and batch, with ``score``, ``gate`` (PA
per-batch BH flag, True for XGB), ``p_copairs`` (PA only) and ``k``.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy.stats import chi2, norm

from prot_loc_benchmark.benchmark.calibration import batch_thresholds, complete_units
from prot_loc_benchmark.benchmark.hits import SETTING, hit_cohorts, sidak_percentile  # noqa: F401 (re-export)
from prot_loc_benchmark.config import BIOREP_PAIRS

COHORTS = ("any_available", "complete_pair_any")
METHODS = ("fisher", "stouffer")
GROUP = [*SETTING, "cohort", "id"]


def cohort_batches(scores: list[pl.DataFrame], task: str, settings: list[tuple[str, str]],
                   biorep_pairs: dict[str, tuple[str, str]] = BIOREP_PAIRS) -> pl.DataFrame:
    """Per-batch variant rows of the any_available and complete_pair_any cohorts.

    Membership is exactly ``hit_cohorts``' shared support (and complete pairs);
    ``k`` counts the allele's batches within each cohort.
    """
    audit = hit_cohorts(scores, task, settings, biorep_pairs)["batch_audit"].filter(pl.col("shared"))
    gate = pl.col("corrected_p_value_vs_ref") < .05 if task == "pa" else pl.lit(True)
    copairs = pl.col("p_value_vs_ref").cast(pl.Float64) if task == "pa" else pl.lit(None, dtype=pl.Float64)
    base = audit.select(*SETTING, "batch", "pair_name", pl.col("allele").alias("id"), "score",
                        gate.alias("gate"), copairs.alias("p_copairs"))
    complete = base.filter(pl.col("batch").n_unique().over(*SETTING, "id", "pair_name") == 2)
    rows = pl.concat([base.with_columns(cohort=pl.lit("any_available")),
                      complete.with_columns(cohort=pl.lit("complete_pair_any"))])
    return rows.with_columns(k=pl.col("batch").n_unique().over(GROUP).cast(pl.Int64))


def control_pair_rows(units: pl.DataFrame, settings: list[tuple[str, str]]) -> pl.DataFrame:
    """Paired control units (both batches, all settings) in the same row layout as variants."""
    rows = complete_units(units, settings, shared=True)
    return rows.select(*SETTING, "batch", "pair_name", pl.col("unit").alias("id"), "gene", "score", "gate",
                       "p_copairs").with_columns(cohort=pl.lit("control_pairs"), k=pl.lit(2, dtype=pl.Int64))


def percentile_any_calls(rows: pl.DataFrame, units: pl.DataFrame, task: str, percentile) -> pl.DataFrame:
    """Any-batch calls with per-batch thresholds at ``percentile(k)`` of each batch's ``units``."""
    ks = sorted(set(rows["k"]))
    thresholds = pl.concat([batch_thresholds(units, task, percentile(k)).drop("q").with_columns(
        k=pl.lit(k, dtype=pl.Int64)) for k in ks])
    joined = rows.join(thresholds, on=[*SETTING, "batch", "k"], how="left")
    if joined["threshold"].null_count():
        raise ValueError("A scored batch has no control threshold")
    return joined.with_columns(batch_hit=(pl.col("score") > pl.col("threshold")) & pl.col("gate")).group_by(
        GROUP).agg(k=pl.col("k").first(), hit=pl.col("batch_hit").any()).sort(GROUP)


def sidak_calls(rows: pl.DataFrame, units: pl.DataFrame, task: str, alpha: float = .05) -> pl.DataFrame:
    return percentile_any_calls(rows, units, task, lambda k: sidak_percentile(k, alpha))


def empirical_p(rows: pl.DataFrame, units: pl.DataFrame, *, leave_self_out: bool = False) -> pl.DataFrame:
    """Add ``p_emp``: one-sided empirical p of ``score`` against the batch's control ``units``.

    Default (a new observation): (1 + #controls >= s) / (n + 1). With
    ``leave_self_out`` the rows are themselves members of ``units`` and are
    compared with the other n-1 controls: (1 + #others >= s) / n = #all >= s / n.
    """
    out = []
    reference = {key: np.sort(frame["score"].to_numpy())
                 for key, frame in units.group_by(*SETTING, "batch")}
    for key, frame in rows.group_by(*SETTING, "batch"):
        ref = reference.get(key)
        if ref is None or not len(ref):
            raise ValueError(f"No controls for {key}")
        s = frame["score"].to_numpy()
        at_least = len(ref) - np.searchsorted(ref, s, side="left")
        p = at_least / len(ref) if leave_self_out else (1 + at_least) / (len(ref) + 1)
        if leave_self_out and (at_least < 1).any():
            raise ValueError("leave_self_out rows must be members of the control population")
        out.append(frame.with_columns(p_emp=pl.Series(p, dtype=pl.Float64)))
    return pl.concat(out).sort(*GROUP, "batch")


def _combine(rows: pl.DataFrame, column: str, method: str) -> pl.DataFrame:
    if method not in METHODS:
        raise ValueError("method must be fisher or stouffer")
    p = rows[column].to_numpy()
    if not np.all((p > 0) & (p <= 1)):
        raise ValueError(f"{column} must be in (0, 1]")
    rows = rows.with_columns(_ln=pl.Series(np.log(p)), _z=pl.Series(norm.isf(p)))
    agg = rows.group_by(GROUP).agg(k=pl.len(), ln=pl.col("_ln").sum(), z=pl.col("_z").sum())
    k, ln, z = agg["k"].to_numpy(), agg["ln"].to_numpy(), agg["z"].to_numpy()
    combined = chi2.sf(-2 * ln, 2 * k) if method == "fisher" else norm.sf(z / np.sqrt(k))
    return agg.select(GROUP).with_columns(pl.Series(column + "_combined", combined))


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH-adjusted q-values (monotone, capped at 1)."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if not n:
        return p
    order = np.argsort(p)
    scaled = p[order] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(scaled[::-1])[::-1].clip(max=1)
    out = np.empty(n)
    out[order] = q
    return out


def combined_gate(rows: pl.DataFrame, method: str) -> pl.DataFrame:
    """PA gate in combined form: combined copairs p, BH within setting and cohort."""
    combined = _combine(rows, "p_copairs", method)
    parts = []
    for _, frame in combined.group_by(*SETTING, "cohort"):
        parts.append(frame.with_columns(gate_q=pl.Series(benjamini_hochberg(frame["p_copairs_combined"].to_numpy()))))
    return pl.concat(parts).select(*GROUP, "gate_q")


def combined_calls(rows: pl.DataFrame, task: str, method: str, alpha: float = .05, *,
                   gate: pl.DataFrame | None = None) -> pl.DataFrame:
    """Combined-test calls from rows carrying ``p_emp``; PA gate computed here unless given."""
    calls = _combine(rows, "p_emp", method).join(rows.group_by(GROUP).agg(k=pl.len()), on=GROUP)
    if task == "pa":
        gate = combined_gate(rows, method) if gate is None else gate
        calls = calls.join(gate, on=GROUP, how="left")
        if calls["gate_q"].null_count():
            raise ValueError("Missing PA combined gate")
        hit = (pl.col("p_emp_combined") < alpha) & (pl.col("gate_q") < alpha)
    else:
        hit = pl.col("p_emp_combined") < alpha
    return calls.with_columns(hit=hit).sort(GROUP)


def rule_calls(rows: pl.DataFrame, units: pl.DataFrame, task: str, rule: str, alpha: float = .05, *,
               leave_self_out: bool = False, gate: pl.DataFrame | None = None) -> pl.DataFrame:
    """Calls of one declared rule ('sidak', 'fisher' or 'stouffer'), or 'original' (per-batch p95, any batch)."""
    if rule == "original":
        return percentile_any_calls(rows, units, task, lambda k: 1 - alpha)
    if rule == "sidak":
        return sidak_calls(rows, units, task, alpha)
    return combined_calls(empirical_p(rows, units, leave_self_out=leave_self_out), task, rule, alpha, gate=gate)


def control_validation(units: pl.DataFrame, task: str, settings: list[tuple[str, str]],
                       rules=("original", "sidak", *METHODS),
                       alpha: float = .05) -> tuple[pl.DataFrame, pl.DataFrame]:
    """In-sample and leave-one-control-gene-out aggregated control hit rates per rule.

    In sample, thresholds/p-values use every control of the batch (combined
    tests compare each unit with the other controls). LOGO uses only the other
    genes' controls; the PA combined gate (independent of the reference
    controls) is taken from the full paired set.
    """
    rows = control_pair_rows(units, settings)
    pair_of = rows.select(*SETTING, "id", "pair_name", "gene").unique()
    in_sample, logo = [], []
    for rule in rules:
        calls = rule_calls(rows, units, task, rule, alpha, leave_self_out=True)
        in_sample.append(calls.join(pair_of, on=[*SETTING, "id"]).with_columns(rule=pl.lit(rule)))
        gate = combined_gate(rows, rule) if task == "pa" and rule in METHODS else None
        for gene in sorted(set(rows["gene"])):
            train, held = units.filter(pl.col("gene") != gene), rows.filter(pl.col("gene") == gene)
            calls = rule_calls(held, train, task, rule, alpha, gate=gate)
            logo.append(calls.join(pair_of, on=[*SETTING, "id"]).with_columns(rule=pl.lit(rule)))
    summarise = lambda frame, by: frame.group_by("rule", *SETTING, *by).agg(
        n_units=pl.len(), n_hits=pl.col("hit").sum().cast(pl.Int64)).with_columns(rate=pl.col("n_hits") / pl.col("n_units"))
    sample = pl.concat(in_sample, how="diagonal_relaxed")
    pooled = pl.concat([summarise(sample, []).with_columns(pair_name=pl.lit("pooled")),
                        summarise(sample, ["pair_name"])], how="diagonal_relaxed")
    held = pl.concat(logo, how="diagonal_relaxed")
    held_out = pl.concat([summarise(held, []).with_columns(gene=pl.lit("pooled")),
                          summarise(held, ["gene"])], how="diagonal_relaxed")
    return pooled.sort("rule", *SETTING, "pair_name"), held_out.sort("rule", *SETTING, "gene")


def author_label_table(alleles: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    """Author positives called and precision on author-labelled alleles per condition/cohort/setting.

    ``labels`` has allele and binary ``label`` (1 positive, 0 negative); other alleles are unlabelled.
    """
    joined = alleles.join(labels.select("allele", "label"), on="allele", how="inner")
    return joined.group_by("condition", "cohort", *SETTING).agg(
        positives_in_cohort=(pl.col("label") == 1).sum(),
        positives_called=((pl.col("label") == 1) & pl.col("hit")).sum(),
        negatives_in_cohort=(pl.col("label") == 0).sum(),
        negatives_called=((pl.col("label") == 0) & pl.col("hit")).sum(),
    ).with_columns(
        precision=pl.when((pl.col("positives_called") + pl.col("negatives_called")) > 0).then(
            pl.col("positives_called") / (pl.col("positives_called") + pl.col("negatives_called"))),
        recall=pl.when(pl.col("positives_in_cohort") > 0).then(
            pl.col("positives_called") / pl.col("positives_in_cohort")),
    ).sort("condition", "cohort", *SETTING)
