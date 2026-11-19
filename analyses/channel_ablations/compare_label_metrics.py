#!/usr/bin/env python3
"""Issue #5 label agreement before vs after intensity matching (issue #4, plan 6b).

Reads ``label-metrics.csv`` files written by ``31_localization_label_metrics.py``
(PR #11) for the baseline and each matched mode, and the ``allele_summary``
of the corresponding reports. Writes

* ``label-metric-deltas.csv``: AUROC, AP, recall, precision, specificity, TP, FP
  per task/setting/cohort/tier, baseline vs matched;
* ``negative-label-hits.csv``: for alleles labelled "normally localized" (0) in
  each tier, how many baseline hits stay hits, stop being hits, or are not
  scored after matching; the same for positive-label (1) alleles.

Read-only on its inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

KEY = ["task", "representation", "channel", "cohort", "tier"]
METRICS = ["n_pos", "n_neg", "AUROC", "AP", "recall", "precision", "specificity", "TP", "FP", "n_hits"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--baseline", nargs=2, required=True, metavar=("LABEL_METRICS_DIR", "REPORT_ROOT"))
    ap.add_argument("--matched", nargs=3, action="append", required=True, metavar=("MODE", "LABEL_METRICS_DIR", "REPORT_ROOT"))
    ap.add_argument("--rule", default="all_retained_batches")
    ap.add_argument("--tiers", nargs="+", default=["L0_author", "L0L1_combined", "L1_text_major_change", "L2_legacy"])
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    base = pl.read_csv(a.baseline[0] + f"/{a.rule}/label-metrics.csv", infer_schema_length=None).select(KEY + METRICS)
    labels = pl.read_csv(a.labels, infer_schema_length=None)
    deltas, hits = [], []
    for mode, lm, reports in a.matched:
        m = pl.read_csv(lm + f"/{a.rule}/label-metrics.csv", infer_schema_length=None).select(KEY + METRICS)
        j = base.join(m, on=KEY, how="full", suffix="_matched", coalesce=True).with_columns(mode=pl.lit(mode))
        for c in ["AUROC", "AP", "recall", "precision", "specificity"]:
            j = j.with_columns((pl.col(f"{c}_matched") - pl.col(c)).alias(f"delta_{c}"))
        deltas.append(j)
        for task in ["xgb", "pa"]:
            b = pl.read_parquet(f"{a.baseline[1]}/{task}-{a.rule}/allele_summary.parquet")
            mm = pl.read_parquet(f"{reports}/{task}-{a.rule}/allele_summary.parquet")
            k = ["representation", "channel", "allele", "cohort"]
            both = b.join(mm.select(*k, pl.col("hit").alias("hit_matched")), on=k, how="left")
            for tier in a.tiers:
                lab = labels.select(pl.col("allele"), pl.col(tier).alias("label")).drop_nulls("label")
                t = both.join(lab, on="allele", how="inner").filter(pl.col("hit"))
                hits.append(t.group_by("representation", "channel", "cohort", "label").agg(
                    pl.len().alias("baseline_hits"), pl.col("hit_matched").eq(True).sum().alias("still_hit"),
                    pl.col("hit_matched").eq(False).sum().alias("lost_scored"),
                    pl.col("hit_matched").is_null().sum().alias("lost_absent"),
                    pl.col("allele").sort().str.join(";").alias("baseline_hit_alleles"),
                    pl.col("allele").filter(pl.col("hit_matched").eq(True)).sort().str.join(";").alias("still_hit_alleles"),
                ).with_columns(task=pl.lit(task), tier=pl.lit(tier), mode=pl.lit(mode)))
    lead = ["mode", "task", "representation", "channel", "cohort", "tier"]
    d = pl.concat(deltas, how="diagonal_relaxed")
    d.select(*lead, *[c for c in d.columns if c not in lead]).sort(lead).write_csv(a.output / "label-metric-deltas.csv")
    h = pl.concat(hits, how="diagonal_relaxed")
    h.select(*lead, "label", *[c for c in h.columns if c not in lead + ["label"]]).sort(lead + ["label"]).write_csv(a.output / "negative-label-hits.csv")
    print(a.output)


if __name__ == "__main__":
    main()
