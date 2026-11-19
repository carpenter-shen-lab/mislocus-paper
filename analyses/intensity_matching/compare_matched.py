#!/usr/bin/env python3
"""Compare intensity-matched scoring with the unmatched baseline (issue #4, plan 6b).

Inputs are completed reports (``22_report_clinical.py`` output) and evaluator
directories; everything is read-only. For each task, ALL rule, matching mode,
setting and hit cohort it writes:

* ``hit-rates.csv``: alleles, hits and hit fraction (baseline, matched, delta);
  the matched report has its own shared support, so denominators are shown;
* ``hits-lost.csv``: of the baseline hits, how many are still hits, are no
  longer hits, or are absent (not scored) under matching; hits gained;
* ``scores.csv``: median allele score (mean AUROC / normalized mAP) on the
  alleles present in both, the median paired delta, and the hit fraction on
  that common allele set (baseline, matched, delta);
* ``controls.csv``: per setting the mean calibration threshold, median NC/PC
  control score and the fraction of control scores above their batch threshold;
* ``ranking.csv``: rank of the settings by hit fraction, baseline vs matched,
  with Kendall tau per cohort;
* ``cells-kept.csv``: matching audit per setting (fraction of reference/variant
  cells kept, cascade step, failures), from ``intensity-matching.parquet``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl
from scipy.stats import kendalltau

KEY = ["representation", "channel", "allele", "cohort"]


def evaluator_dirs(run: Path, task: str) -> list[tuple[str, str, str, Path]]:
    out = []
    for d in sorted((run / "scores" / task).glob("*/*/*")):
        if (d / "evaluation.json").exists():
            out.append((d.parts[-3], d.parts[-2], d.parts[-1], d))
    return out


def controls(task: str, rows: list[tuple[str, str, str, Path]], label: str) -> pl.DataFrame:
    recs = []
    for model, channel, batch, d in rows:
        c = pl.read_parquet(d / "controls.parquet")
        s = pl.read_parquet(d / "scores.parquet")
        thr = float(s["null_threshold" if task == "xgb" else "null_threshold_p95"].drop_nulls()[0])
        v = c["auroc" if task == "xgb" else "mAP_vs_ref_norm"]
        recs.append({"representation": model, "channel": channel, "batch": batch, "threshold": thr,
                     "n_controls": c.height, "controls_above": int((v > thr).sum()),
                     "median_NC": c.filter(pl.col("category") == "NC")["auroc" if task == "xgb" else "mAP_vs_ref_norm"].median(),
                     "median_PC": c.filter(pl.col("category") == "PC")["auroc" if task == "xgb" else "mAP_vs_ref_norm"].median(),
                     "n_scored": s.height, "n_reporting_hits": int(s["reporting_hit"].sum())})
    df = pl.DataFrame(recs)
    return (df.group_by("representation", "channel").agg(
        pl.col("threshold").mean().alias(f"mean_threshold_{label}"),
        (pl.col("controls_above").sum() / pl.col("n_controls").sum()).alias(f"control_frac_above_{label}"),
        pl.col("median_NC").median().alias(f"median_NC_{label}"), pl.col("median_PC").median().alias(f"median_PC_{label}"),
        pl.col("n_controls").sum().alias(f"n_controls_{label}"),
        (pl.col("n_reporting_hits").sum() / pl.col("n_scored").sum()).alias(f"batch_hit_rate_{label}")))


def cells_kept(task: str, rows) -> pl.DataFrame:
    recs = []
    for model, channel, batch, d in rows:
        a = pl.read_parquet(d / "intensity-matching.parquet")
        is_ctrl = pl.col("is_control") if task == "xgb" else pl.col("population") == "control"
        exp, ctrl = a.filter(~is_ctrl), a.filter(is_ctrl)
        unsupported = 0
        if task == "pa":  # comparison-level exclusions (no T4 query left with a cross-plate positive)
            unsupported = int((exp["plate"] == "ALL").sum())
            exp, ctrl = exp.filter(pl.col("plate") != "ALL"), ctrl.filter(pl.col("plate") != "ALL")
        ok = exp.filter(pl.col("status") == "ok")
        recs.append({"representation": model, "channel": channel, "batch": batch, "units": exp.height,
                     "alleles_unsupported_after_matching": unsupported,
                     "units_failed": exp.height - ok.height,
                     "ref_input": int(exp["n_ref_input"].sum()), "var_input": int(exp["n_var_input"].sum()),
                     "ref_kept": int(ok["n_ref_kept"].sum()), "var_kept": int(ok["n_var_kept"].sum()),
                     "missing_intensity": int(exp["n_missing_intensity"].sum()),
                     "cascade_step1": int((ok["cascade_step"] == 1).sum()),
                     "control_units": ctrl.height, "control_units_failed": int((ctrl["status"] != "ok").sum())})
    df = pl.DataFrame(recs)
    return df.group_by("representation", "channel").agg(
        pl.col("units").sum(), pl.col("units_failed").sum(), pl.col("cascade_step1").sum(),
        pl.col("alleles_unsupported_after_matching").sum(),
        (pl.col("ref_kept").sum() / pl.col("ref_input").sum()).alias("ref_frac_kept"),
        (pl.col("var_kept").sum() / pl.col("var_input").sum()).alias("var_frac_kept"),
        pl.col("missing_intensity").sum(), pl.col("control_units").sum(), pl.col("control_units_failed").sum()
    ).sort("representation", "channel")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comparison", nargs=6, action="append", required=True,
                    metavar=("TASK", "RULE", "MODE", "BASELINE_REPORT", "MATCHED_REPORT", "MATCHED_RUN"))
    ap.add_argument("--baseline-run", type=Path, required=True, help="launcher output holding the baseline evaluator dirs")
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    hit_rows, lost_rows, score_rows, rank_rows, ctrl_rows, kept_rows = [], [], [], [], [], []
    for task, rule, mode, base_report, matched_report, matched_run in a.comparison:
        tag = dict(task=task, all_rule=rule, mode=mode)
        b = pl.read_parquet(Path(base_report) / "allele_summary.parquet")
        m = pl.read_parquet(Path(matched_report) / "allele_summary.parquet")
        bd = pl.read_parquet(Path(base_report) / "denominators.parquet")
        md = pl.read_parquet(Path(matched_report) / "denominators.parquet")
        hr = bd.join(md, on=["representation", "channel", "cohort"], suffix="_matched").with_columns(
            delta_hit_fraction=pl.col("hit_fraction_matched") - pl.col("hit_fraction"))
        hit_rows.append(hr.with_columns(**{k: pl.lit(v) for k, v in tag.items()}))
        j = b.join(m, on=KEY, how="left", suffix="_matched")
        lost = j.filter(pl.col("hit")).group_by("representation", "channel", "cohort").agg(
            pl.len().alias("baseline_hits"), pl.col("hit_matched").eq(True).sum().alias("still_hit"),
            pl.col("hit_matched").eq(False).sum().alias("lost_scored"), pl.col("hit_matched").is_null().sum().alias("lost_absent"))
        # Matched hits that were not baseline hits (explicit names: a polars right join
        # suffixes the right frame's columns, which previously swapped the roles).
        gained = m.select(*KEY, pl.col("hit").alias("hit_matched")).join(
            b.select(*KEY, pl.col("hit").alias("hit_base")), on=KEY, how="left").filter(
            pl.col("hit_matched") & ~pl.col("hit_base").fill_null(False)).group_by("representation", "channel", "cohort").agg(
            pl.len().alias("gained"))
        lost = lost.join(gained, on=["representation", "channel", "cohort"], how="left").with_columns(
            pl.col("gained").fill_null(0), (1 - pl.col("still_hit") / pl.col("baseline_hits")).alias("share_lost"))
        lost_rows.append(lost.with_columns(**{k: pl.lit(v) for k, v in tag.items()}))
        both = b.join(m, on=KEY, how="inner", suffix="_matched")
        sc = both.group_by("representation", "channel", "cohort").agg(
            pl.len().alias("n_common"), pl.col("mean_score").median().alias("median_score"),
            pl.col("mean_score_matched").median().alias("median_score_matched"),
            (pl.col("mean_score_matched") - pl.col("mean_score")).median().alias("median_paired_delta"),
            pl.corr("mean_score", "mean_score_matched", method="spearman").alias("spearman_base_vs_matched"),
            pl.col("hit").mean().alias("hit_fraction_common"), pl.col("hit_matched").mean().alias("hit_fraction_matched_common"))
        sc = sc.with_columns((pl.col("hit_fraction_matched_common") - pl.col("hit_fraction_common")).alias("delta_hit_fraction_common"))
        score_rows.append(sc.with_columns(**{k: pl.lit(v) for k, v in tag.items()}))
        for cohort in hr["cohort"].unique().sort():
            c = hr.filter(pl.col("cohort") == cohort).with_columns(
                pl.col("hit_fraction").rank("min", descending=True).alias("rank_baseline"),
                pl.col("hit_fraction_matched").rank("min", descending=True).alias("rank_matched"))
            tau = kendalltau(c["hit_fraction"].to_list(), c["hit_fraction_matched"].to_list()).statistic
            rank_rows.append(c.select("representation", "channel", "cohort", "hit_fraction", "hit_fraction_matched",
                                      "rank_baseline", "rank_matched").with_columns(
                kendall_tau=pl.lit(tau), **{k: pl.lit(v) for k, v in tag.items()}))
        if rule == "all_retained_batches":  # evaluator-level tables do not depend on the ALL rule
            base_dirs = [r for r in evaluator_dirs(a.baseline_run, task)]
            new_dirs = evaluator_dirs(Path(matched_run), task)
            ctrl = controls(task, base_dirs, "baseline").join(controls(task, new_dirs, "matched"), on=["representation", "channel"])
            ctrl_rows.append(ctrl.with_columns(task=pl.lit(task), mode=pl.lit(mode)))
            kept_rows.append(cells_kept(task, new_dirs).with_columns(task=pl.lit(task), mode=pl.lit(mode)))
    out = {"hit-rates": hit_rows, "hits-lost": lost_rows, "scores": score_rows, "ranking": rank_rows,
           "controls": ctrl_rows, "cells-kept": kept_rows}
    summary = {}
    for name, frames in out.items():
        df = pl.concat(frames, how="diagonal_relaxed")
        lead = [c for c in ["task", "all_rule", "mode", "representation", "channel", "cohort"] if c in df.columns]
        df = df.select(*lead, *[c for c in df.columns if c not in lead]).sort(lead)
        df.write_csv(a.output / f"{name}.csv")
        summary[name] = df.height
    (a.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
