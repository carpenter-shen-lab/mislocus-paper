#!/usr/bin/env python3
"""Condense issue-4 combined reports into small comparison tables (CSV + JSON).

Inputs: report directories written by 22_report_clinical.py (from
combined_report_cmds.py), plus the command list that produced them (to find the
completed evaluator directory of every setting/batch). Read-only.

Per setting it reports:
* hit fractions per cohort (any_available, complete_pair_any, complete_pair_all) from hit-rate-table.csv;
* ClinVar P/LP-vs-B/LB precision/recall/F1 and Fisher q (lenient and stringent cohorts);
* control levels from the evaluator outputs: XGB median NC / PC control AUROC, mean p95
  threshold, and fraction of control classifiers strictly above their batch threshold;
  PA mean p95 control threshold and fraction of control scores above it;
* experimental score level: median allele AUROC (XGB) / median normalized mAP (PA).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import polars as pl


def control_levels(task: str, dirs: list[Path]) -> dict:
    ctrl, scores = [], []
    for d in dirs:
        c = pl.read_parquet(d / "controls.parquet")
        s = pl.read_parquet(d / "scores.parquet")
        thr_col = "null_threshold" if task == "xgb" else "null_threshold_p95"
        thr = s[thr_col].drop_nulls().unique()
        t = float(thr[0]) if len(thr) else float("nan")
        val = "auroc" if task == "xgb" else "mAP_vs_ref_norm"
        ctrl.append(c.select(pl.col("category"), pl.col(val).alias("v"), pl.lit(t).alias("thr")))
        scores.append(s.select(pl.col("auroc_mean" if task == "xgb" else "mAP_vs_ref_norm").alias("v"),
                               pl.lit(t).alias("thr")))
    c = pl.concat(ctrl)
    s = pl.concat(scores)
    out = {
        "mean_batch_threshold": float(c["thr"].unique().mean()),
        "control_frac_above_threshold": float((c["v"] > c["thr"]).mean()),
        "n_controls": c.height,
        "median_experimental_score": float(s["v"].median()),
    }
    for cat in ("NC", "PC"):
        sub = c.filter(pl.col("category") == cat)
        out[f"median_{cat}_control"] = float(sub["v"].median()) if sub.height else None
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--commands", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    rows, clin = [], []
    for argv in json.loads(a.commands.read_text()):
        task = argv[argv.index("--task") + 1]
        rule = argv[argv.index("--all-rule") + 1]
        report = Path(argv[argv.index("--output") + 1])
        dirs = defaultdict(list)
        for i, tok in enumerate(argv):
            if tok == "--completed-input":
                dirs[argv[i + 1]].append(Path(argv[i + 3]))
        channels = {}
        for i, tok in enumerate(argv):
            if tok == "--setting":
                channels.setdefault(argv[i + 1], []).append(argv[i + 2])
        hr = pl.read_csv(report / "hit-rate-table.csv")
        bs = pl.read_csv(report / "binary-statistics.csv")
        for model, chans in channels.items():
            for ch in chans:
                # completed-input dirs are per model; channel-specific dirs end with /<channel>/<batch> for new runs
                ds = [d for d in dirs[model] if d.parent.name == ch or "scores" not in d.parts] or dirs[model]
                ds = [d for d in ds if (d / "evaluation.json").exists()
                      and json.loads((d / "evaluation.json").read_text())["channels"].keys() == {ch}]
                levels = control_levels(task, ds)
                row = {"task": task, "all_rule": rule, "representation": model, "channel": ch, "batches": len(ds)}
                for r in hr.filter((pl.col("representation") == model) & (pl.col("channel") == ch)).iter_rows(named=True):
                    row[f"hit_{r['cohort']}"] = r["hit_fraction"]
                    row[f"n_{r['cohort']}"] = r["n_alleles"]
                    row[f"hits_{r['cohort']}"] = r["n_hits"]
                row.update(levels)
                rows.append(row)
                for r in bs.filter((pl.col("representation") == model) & (pl.col("channel") == ch)
                                   & (pl.col("predictor") == "clinvar")).iter_rows(named=True):
                    clin.append({"task": task, "all_rule": rule, "representation": model, "channel": ch,
                                 "cohort": r["cohort"], "labelled": r["labelled_alleles"], "TP": r["TP"], "FP": r["FP"],
                                 "precision": r["precision"], "recall": r["recall"], "F1": r["F1"],
                                 "fisher_q": r["fisher_q"]})
    a.output.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(a.output / "summary.csv")
    pl.DataFrame(clin).write_csv(a.output / "clinvar.csv")
    (a.output / "summary.json").write_text(json.dumps({"summary": rows, "clinvar": clin}, indent=1) + "\n")
    with pl.Config(tbl_rows=100, tbl_cols=30, tbl_width_chars=250):
        print(pl.DataFrame(rows).select("task", "all_rule", "representation", "channel", "batches",
                                        "hit_any_available", "hit_complete_pair_any", "hit_complete_pair_all",
                                        "median_NC_control", "median_PC_control", "mean_batch_threshold",
                                        "control_frac_above_threshold", "median_experimental_score"))


if __name__ == "__main__":
    main()
