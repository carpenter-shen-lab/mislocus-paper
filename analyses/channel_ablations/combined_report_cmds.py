#!/usr/bin/env python3
"""Emit 22_report_clinical.py commands that combine new issue-4 evaluations with baselines.

Baselines are read-only completed evaluator directories of the frozen corrected-T4
reference (`job-reference-index.csv`), which run 002 reproduces. New settings are
read from a launcher output directory. Shared support is computed across all
requested settings of one report, so each comparison table is one report.
Prints one JSON list of argv lists (one per task x ALL rule).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BATCHES = ["2024_01_23_Batch_7", "2024_02_06_Batch_8", "2025_01_27_Batch_13",
           "2025_01_28_Batch_14", "2025_03_17_Batch_15", "2025_03_17_Batch_16"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference-index", type=Path, required=True)
    ap.add_argument("--baseline", nargs=2, action="append", default=[], metavar=("MODEL", "CHANNEL"))
    ap.add_argument("--new", nargs=3, action="append", default=[], metavar=("MODEL", "CHANNEL", "RUN_OUTPUT"))
    ap.add_argument("--annotations", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", default=["xgb", "pa"])
    ap.add_argument("--all-rules", nargs="+", default=["all_retained_batches", "any_complete_pair"])
    a = ap.parse_args()
    index = list(csv.DictReader(a.reference_index.open()))
    commands = []
    for task in a.tasks:
        for rule in a.all_rules:
            argv = [sys.executable, "-I", "-B", str(ROOT / "pipeline/reports/22_report_clinical.py"), "--task", task,
                    "--annotations", str(a.annotations), "--all-rule", rule,
                    "--predictors", "clinvar", "alphamissense", "esm1b", "revel", "mutpred",
                    "--output", str(a.output / f"{task}-{rule}")]
            for model, channel in a.baseline:
                argv += ["--setting", model, channel]
                for batch in BATCHES:
                    rows = [r for r in index if r["task"] == task and r["model"] == model
                            and r["batch"] == batch and r["channels"] == channel]
                    if len(rows) != 1:
                        raise SystemExit(f"expected one reference job for {task} {model} {channel} {batch}, got {len(rows)}")
                    argv += ["--completed-input", model, batch, rows[0]["evaluation_directory"]]
            for model, channel, run in a.new:
                argv += ["--setting", model, channel]
                for batch in BATCHES:
                    d = Path(run) / "scores" / task / model / channel / batch
                    argv += ["--completed-input", model, batch, str(d)]
            commands.append(argv)
    print(json.dumps(commands))


if __name__ == "__main__":
    main()
