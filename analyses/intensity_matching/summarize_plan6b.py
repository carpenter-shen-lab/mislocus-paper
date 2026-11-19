#!/usr/bin/env python3
"""Markdown summary of the plan 6b comparison tables (issue #4).

Reads the CSVs written by ``compare_matched.py`` and ``compare_label_metrics.py``
and prints compact tables: hit fractions and deltas, share of baseline hits lost,
median paired score change, control levels, ranking, cells kept, and label agreement.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


def md(df: pl.DataFrame, floats: int = 3) -> str:
    cols = df.columns
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.iter_rows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append("–" if v != v else f"{v:.{floats}f}")
            else:
                cells.append("–" if v is None else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def setting(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns((pl.col("representation") + ":" + pl.col("channel")).alias("setting"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comparison", type=Path, required=True)
    ap.add_argument("--labels", type=Path)
    ap.add_argument("--rule", default="all_retained_batches")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    c = a.comparison
    parts = ["# Plan 6b: intensity-matched vs unmatched scoring\n"]
    hr = setting(pl.read_csv(c / "hit-rates.csv"))
    lost = setting(pl.read_csv(c / "hits-lost.csv"))
    sc = setting(pl.read_csv(c / "scores.csv"))
    for task in ["xgb", "pa"]:
        for cohort in ["any_available", "complete_pair_all"]:
            t = hr.filter((pl.col("task") == task) & (pl.col("cohort") == cohort) & (pl.col("all_rule") == a.rule))
            if t.is_empty():
                continue
            wide = t.pivot(on="mode", index=["setting", "n_alleles", "hit_fraction"],
                           values=["n_alleles_matched", "hit_fraction_matched", "delta_hit_fraction"])
            l = lost.filter((pl.col("task") == task) & (pl.col("cohort") == cohort) & (pl.col("all_rule") == a.rule)).pivot(
                on="mode", index="setting", values=["share_lost", "lost_absent"])
            s = sc.filter((pl.col("task") == task) & (pl.col("cohort") == cohort) & (pl.col("all_rule") == a.rule)).pivot(
                on="mode", index="setting", values="median_paired_delta")
            s = s.rename({k: f"median_score_delta_{k}" for k in s.columns if k != "setting"})
            common = sc.filter((pl.col("task") == task) & (pl.col("cohort") == cohort) & (pl.col("all_rule") == a.rule)).pivot(
                on="mode", index="setting", values="delta_hit_fraction_common")
            common = common.rename({k: f"delta_hit_fraction_common_{k}" for k in common.columns if k != "setting"})
            wide = (wide.join(l, on="setting", how="left").join(s, on="setting", how="left")
                    .join(common, on="setting", how="left").sort("hit_fraction", descending=True))
            parts.append(f"## {task.upper()}, cohort `{cohort}`, ALL rule `{a.rule}`\n")
            parts.append(md(wide))
    rank = setting(pl.read_csv(c / "ranking.csv")).filter(pl.col("all_rule") == a.rule)
    parts.append("## Ranking by hit fraction (Kendall tau baseline vs matched)\n")
    parts.append(md(rank.group_by("task", "mode", "cohort").agg(pl.col("kendall_tau").first()).sort("task", "mode", "cohort")))
    for task in ["xgb", "pa"]:
        for cohort in ["any_available", "complete_pair_all"]:
            r = rank.filter((pl.col("task") == task) & (pl.col("cohort") == cohort))
            if r.is_empty():
                continue
            parts.append(f"### Ranks, {task.upper()} `{cohort}`\n")
            parts.append(md(r.pivot(on="mode", index=["setting", "rank_baseline"], values="rank_matched").sort("rank_baseline")))
    ctrl = setting(pl.read_csv(c / "controls.csv"))
    parts.append("## Controls (evaluator level)\n")
    parts.append(md(ctrl.select("task", "mode", "setting", *[x for x in ctrl.columns if x.startswith(("mean_threshold", "control_frac", "median_NC", "median_PC", "batch_hit_rate"))])
                    .sort("task", "mode", "setting")))
    kept = setting(pl.read_csv(c / "cells-kept.csv"))
    parts.append("## Cells kept by matching (experimental units)\n")
    parts.append(md(kept.select("task", "mode", "setting", *[x for x in kept.columns if x not in ("task", "mode", "setting", "representation", "channel")]).sort("task", "mode", "setting")))
    if a.labels:
        d = setting(pl.read_csv(a.labels / "label-metric-deltas.csv", infer_schema_length=None))
        parts.append("## Lacoste label agreement (issue #5), tier L0_author and L0L1_combined\n")
        for tier in ["L0_author", "L0L1_combined"]:
            t = d.filter((pl.col("tier") == tier) & (pl.col("cohort") == "any_available"))
            parts.append(f"### {tier}, cohort any_available\n")
            parts.append(md(t.select("mode", "task", "setting", "n_pos", "n_neg", "AUROC", "AUROC_matched", "recall", "recall_matched",
                                     "specificity", "specificity_matched", "FP", "FP_matched").sort("task", "mode", "setting")))
        h = setting(pl.read_csv(a.labels / "negative-label-hits.csv", infer_schema_length=None))
        parts.append("### Baseline hits on labelled alleles that survive matching (L0L1_combined, any_available)\n")
        parts.append(md(h.filter((pl.col("tier") == "L0L1_combined") & (pl.col("cohort") == "any_available"))
                        .select("mode", "task", "setting", "label", "baseline_hits", "still_hit", "lost_scored", "lost_absent")
                        .sort("task", "mode", "setting", "label")))
    a.output.write_text("\n".join(parts))
    print(a.output)


if __name__ == "__main__":
    main()
