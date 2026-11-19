#!/usr/bin/env python3
"""One comparison table for the issue #9 baselines next to the 9 protocol-T4-v2 settings.

The inputs are completed outputs; nothing is recomputed:

* ``--report TASK DIR``: a 22_report_clinical.py report. It supplies the median and
  mean per-allele score of the complete_pair_any cohort (XGB: mean T4 AUROC; PA:
  normalized mAP; abundance: s/(1+s) of |log2| shown as raw |log2|).
* ``--comparison TASK DIR``: 32_protocol_comparison.py output. It supplies the hit
  rate under v2-sidak (complete_pair_any) and v2-strict (complete_pair_all), each with
  a gene-bootstrap CI; control hit rates per rule; pooled and within-gene ClinVar; and
  L0_author positives called.
* ``--label-metrics DIR``: 31_localization_label_metrics.py output, for the L0_author
  AUROC with its gene-clustered CI.
* ``--hpa MODEL DIR``: 21_evaluate_features.py hpa outputs. For locations with at
  least 3 measured genes, it reports the mean normalized mAP and the number with
  BH q < 0.05.

Writes ``summary.csv`` and ``summary.md``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

KEY = ["representation", "channel"]


def fmt(v, lo=None, hi=None, d=2, pct=False):
    if v is None:
        return "–"
    m = 100 if pct else 1
    s = f"{v * m:.{0 if pct else d}f}{'%' if pct else ''}"
    if lo is not None and hi is not None:
        s += f" [{lo * m:.{0 if pct else d}f}–{hi * m:.{0 if pct else d}f}]"
    return s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", nargs=2, action="append", default=[], metavar=("TASK", "DIR"))
    ap.add_argument("--comparison", nargs=2, action="append", default=[], metavar=("TASK", "DIR"))
    ap.add_argument("--label-metrics", type=Path, action="append", default=[])
    ap.add_argument("--hpa", nargs=2, action="append", default=[], metavar=("MODEL", "DIR"))
    ap.add_argument("--degenerate", nargs="*", default=[], metavar="MODEL:CHANNEL",
                    help="single-feature settings whose PA/HPA (cosine on one dimension = sign agreement, ties) are "
                         "shown as n/a in the markdown (values stay in summary.csv)")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    rows = []
    for task, directory in a.report:
        s = pl.read_parquet(Path(directory) / "allele_summary.parquet").filter(pl.col("cohort") == "complete_pair_any")
        raw = pl.when(pl.col("representation") == "cell_count_abundance").then(
            pl.col("mean_score") / (1 - pl.col("mean_score"))).otherwise(pl.col("mean_score"))
        rows.append(s.with_columns(raw.alias("score")).group_by(KEY).agg(
            pl.col("score").median().alias("score_median"), pl.col("score").mean().alias("score_mean"),
            pl.len().alias("n_alleles")).with_columns(task=pl.lit(task)))
    table = pl.concat(rows)
    parts = []
    for task, directory in a.comparison:
        d = Path(directory)
        part = table.filter(pl.col("task") == task).select(*KEY, "task")
        h = pl.read_csv(d / "hit-rates.csv").filter(pl.col("task") == task)
        for cond, cohort, name in [("v2-sidak", "complete_pair_any", "sidak"), ("v2-strict", "complete_pair_all", "strict")]:
            part = part.join(h.filter((pl.col("condition") == cond) & (pl.col("cohort") == cohort)).select(
                *KEY, pl.col("hit_rate").alias(f"{name}_rate"), pl.col("ci_low").alias(f"{name}_lo"),
                pl.col("ci_high").alias(f"{name}_hi"), pl.col("n_hits").alias(f"{name}_hits"),
                pl.col("rank").alias(f"{name}_rank")), on=KEY, how="left")
        c = pl.read_csv(d / "control-validation.csv").filter(pl.col("task") == task)
        c = c.group_by("rule", *KEY).agg(pl.col("n_hits").sum(), pl.col("n_units").sum()).with_columns(
            rate=pl.col("n_hits") / pl.col("n_units"))
        for rule in ["sidak", "strict"]:
            part = part.join(c.filter(pl.col("rule") == rule).select(
                *KEY, pl.col("rate").alias(f"control_{rule}_rate"), pl.col("n_units").alias(f"control_units_{rule}")),
                on=KEY, how="left")
        k = pl.read_csv(d / "clinvar.csv").filter((pl.col("task") == task) & (pl.col("condition") == "v2-sidak")
                                                  & (pl.col("cohort") == "complete_pair_any"))
        part = part.join(k.select(*KEY, "TP", "FP", "fisher_p",
                                  pl.col("pooled_score_AUROC").alias("clinvar_auroc"),
                                  pl.col("within_score_AUROC").alias("clinvar_within_auroc"),
                                  pl.col("within_score_AUROC_perm_p").alias("clinvar_within_p")), on=KEY, how="left")
        al = pl.read_csv(d / "author-labels.csv").filter((pl.col("task") == task) & (pl.col("condition") == "v2-sidak")
                                                          & (pl.col("cohort") == "complete_pair_any"))
        part = part.join(al.select(*KEY, pl.col("positives_called").alias("L0_pos_called"),
                                   pl.col("positives_in_cohort").alias("L0_pos"),
                                   pl.col("negatives_called").alias("L0_neg_called"),
                                   pl.col("negatives_in_cohort").alias("L0_neg")), on=KEY, how="left")
        parts.append(part)
    if parts:
        table = table.join(pl.concat(parts, how="diagonal_relaxed"), on=[*KEY, "task"], how="left")
    if a.label_metrics:
        lm = pl.concat([pl.read_csv(directory / "label-metrics.csv") for directory in a.label_metrics]).filter(
            (pl.col("tier") == "L0_author") & (pl.col("cohort") == "complete_pair_any"))
        lm = lm.select(*KEY, "task", pl.col("AUROC").alias("L0_auroc"), pl.col("AUROC_lo").alias("L0_lo"),
                       pl.col("AUROC_hi").alias("L0_hi"), pl.col("AUROC_perm_p").alias("L0_perm_p"))
        table = table.join(lm, on=[*KEY, "task"], how="left")
    hpa = []
    for model, directory in a.hpa:
        s = pl.read_parquet(Path(directory) / "scores.parquet").filter(pl.col("measured_gene_count") >= 3)
        hpa.append(s.group_by("channel").agg(pl.col("mAP_hpa_norm").mean().alias("hpa_mAP_norm"),
                                             pl.col("below_corrected_p_hpa").sum().alias("hpa_sig"),
                                             pl.len().alias("hpa_locations")).with_columns(representation=pl.lit(model)))
    if hpa:
        table = table.join(pl.concat(hpa), on=KEY, how="left")
    table = table.sort("task", "sidak_rate", descending=[False, True], nulls_last=True)
    a.output.mkdir(parents=True, exist_ok=True)
    table.write_csv(a.output / "summary.csv")
    lines = []
    for task in table["task"].unique(maintain_order=True):
        t = table.filter(pl.col("task") == task)
        score = {"xgb": "median AUROC", "pa": "mean norm. mAP"}[task]
        lines += [f"### {task.upper()}", "",
                  f"| Setting | n | {score} | Sidak hit rate [gene-boot CI] | strict [CI] | ctrl Sidak / strict | "
                  "ClinVar AUROC pooled / within (p) | L0 AUROC [CI] | L0 + called | HPA mAP_norm (sig/loc) |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in t.iter_rows(named=True):
            if task == "pa" and f"{r['representation']}:{r['channel']}" in a.degenerate:
                lines.append(f"| {r['representation']}:{r['channel']} | {r['n_alleles']} | n/a: single feature, cosine "
                             "degenerate (sign only); PA/HPA not interpretable |  |  |  |  |  |  |  |")
                continue
            sc = r["score_median"] if task == "xgb" else r["score_mean"]
            if r["representation"] == "cell_count_abundance":
                sc_s = f"{r['score_median']:.2f} (median abs log2)"
            else:
                sc_s = fmt(sc, d=3)
            hp = None if f"{r['representation']}:{r['channel']}" in a.degenerate else r.get("hpa_mAP_norm")
            lines.append(
                f"| {r['representation']}:{r['channel']} | {r['n_alleles']} | {sc_s} | "
                f"{fmt(r['sidak_rate'], r['sidak_lo'], r['sidak_hi'], pct=True)} | "
                f"{fmt(r['strict_rate'], r['strict_lo'], r['strict_hi'], pct=True)} | "
                f"{fmt(r['control_sidak_rate'], pct=True)} / {fmt(r['control_strict_rate'], pct=True)} | "
                f"{fmt(r['clinvar_auroc'])} / {fmt(r['clinvar_within_auroc'])} ({fmt(r['clinvar_within_p'], d=3)}) | "
                f"{fmt(r.get('L0_auroc'), r.get('L0_lo'), r.get('L0_hi'))} | {r.get('L0_pos_called')}/{r.get('L0_pos')} | "
                + (f"{hp:.3f} ({r['hpa_sig']}/{r['hpa_locations']})" if hp is not None else "–") + " |")
        lines.append("")
    (a.output / "summary.md").write_text("\n".join(lines) + "\n")
    (a.output / "inputs.json").write_text(json.dumps(vars(a), default=str, indent=1) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
