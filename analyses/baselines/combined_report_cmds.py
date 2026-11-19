#!/usr/bin/env python3
"""Emit one ``22_report_clinical.py`` command that adds issue-9 settings to the 9 reference settings.

The reference settings and their completed evaluations are taken verbatim from the
``report-<task>`` step of a completed launcher run (run 002's ``steps.jsonl``). With
``--score-root OLD=NEW``, the completed inputs under OLD are read from NEW instead.
That is how protocol v2 swaps in #18's XGB re-scores, as in #18's ``rereport.py``.
New settings come from launcher-style score trees
(``<run>/scores/<task>/<model>/<channel>/<batch>``). Shared support is computed
across every setting of the report, so the output is one comparison table.
Prints the argv as JSON.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BATCHES = ["2024_01_23_Batch_7", "2024_02_06_Batch_8", "2025_01_27_Batch_13",
           "2025_01_28_Batch_14", "2025_03_17_Batch_15", "2025_03_17_Batch_16"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=["xgb", "pa"], required=True)
    ap.add_argument("--reference-steps", type=Path, required=True, help="steps.jsonl of the completed reference run")
    ap.add_argument("--score-root", help="OLD=NEW: read reference completed inputs under OLD from NEW")
    ap.add_argument("--new", nargs=3, action="append", default=[], metavar=("MODEL", "CHANNEL", "RUN_OUTPUT"))
    ap.add_argument("--any-rule", default="sidak")
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    records = [json.loads(line) for line in a.reference_steps.read_text().splitlines()]
    record, = [r for r in records if r["stage"] == f"report-{a.task}" and r["exit_status"] == 0]
    command = record["command"]
    start = next(i for i, part in enumerate(command) if part.endswith("22_report_clinical.py"))
    args = command[start + 1:]
    args[args.index("--output") + 1] = str(a.output)
    if "--any-rule" in args:
        raise SystemExit("reference report already declares an any-rule; refusing to override")
    if a.score_root:
        old, new = a.score_root.split("=", 1)
        replaced = 0
        for j, part in enumerate(args):
            if part.startswith(old + "/"):
                args[j] = new + part[len(old):]
                replaced += 1
        if replaced != 54:
            raise SystemExit(f"expected 54 completed inputs under {old}, replaced {replaced}")
    for model, channel, run in a.new:
        args += ["--setting", model, channel]
        for batch in BATCHES:
            directory = Path(run) / "scores" / a.task / model / channel / batch
            if not (directory / "evaluation.json").is_file():
                raise SystemExit(f"missing completed evaluation {directory}")
            args += ["--completed-input", model, batch, str(directory)]
    args += ["--any-rule", a.any_rule]
    print(json.dumps([a.python, "-I", "-B", str(ROOT / "pipeline/reports/22_report_clinical.py"), *args]))


if __name__ == "__main__":
    main()
