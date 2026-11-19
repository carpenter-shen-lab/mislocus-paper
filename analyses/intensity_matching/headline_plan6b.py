#!/usr/bin/env python3
"""Compact plan 6b headline tables (issue #4): one row per setting, all matching modes side by side.

Reads ``hit-rates.csv``, ``hits-lost.csv`` and ``scores.csv`` written by
``compare_matched.py``. Columns: baseline alleles and hit fraction; per mode the
alleles in the matched report's shared support and its hit fraction; the share
of baseline hits that are not hits after matching; and the median paired change
of the allele score (mean AUROC for XGB, normalized mAP for PA).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

MODES = {"gfp": "gfp", "gfp_size": "size", "4ch": "4ch"}


def md(df: pl.DataFrame) -> str:
    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for r in df.iter_rows():
        rows.append("| " + " | ".join("–" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comparison", type=Path, required=True)
    ap.add_argument("--rule", default="all_retained_batches")
    ap.add_argument("--cohorts", nargs="+", default=["any_available", "complete_pair_all"])
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    c = a.comparison
    tables = {n: pl.read_csv(c / f"{n}.csv").with_columns((pl.col("representation") + ":" + pl.col("channel")).alias("setting"))
              for n in ["hit-rates", "hits-lost", "scores"]}
    parts = [f"# Plan 6b headline, ALL rule `{a.rule}`\n"]
    for task in ["xgb", "pa"]:
        for cohort in a.cohorts:
            sel = {n: t.filter((pl.col("task") == task) & (pl.col("all_rule") == a.rule) & (pl.col("cohort") == cohort)
                               & pl.col("mode").is_in(list(MODES))) for n, t in tables.items()}
            h = sel["hit-rates"]
            out = h.group_by("setting").agg(pl.col("n_alleles").first().alias("n"), pl.col("hit_fraction").first().alias("base"))
            for mode, short in MODES.items():
                hm = h.filter(pl.col("mode") == mode).select("setting", pl.col("n_alleles_matched").alias(f"n_{short}"),
                                                            pl.col("hit_fraction_matched").alias(short))
                lm = sel["hits-lost"].filter(pl.col("mode") == mode).select("setting", pl.col("share_lost").alias(f"lost_{short}"))
                sm = sel["scores"].filter(pl.col("mode") == mode).select("setting", pl.col("median_paired_delta").alias(f"dscore_{short}"))
                out = out.join(hm, on="setting", how="left").join(lm, on="setting", how="left").join(sm, on="setting", how="left")
            order = ["setting", "n", "base"] + [f"{p}{s}" for s in MODES.values() for p in ("n_", "")] \
                + [f"lost_{s}" for s in MODES.values()] + [f"dscore_{s}" for s in MODES.values()]
            parts.append(f"## {task.upper()}, cohort `{cohort}`\n")
            parts.append(md(out.select(order).sort("base", descending=True)) + "\n")
    a.output.write_text("\n".join(parts))
    print(a.output)


if __name__ == "__main__":
    main()
