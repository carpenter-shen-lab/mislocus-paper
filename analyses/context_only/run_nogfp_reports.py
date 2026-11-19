#!/usr/bin/env python3
"""Issue #29: combined protocol-v2 reports = issue #28's ``main`` report set + the four NOGFP settings.

The base is #28's recorded ``reports/main/commands.json`` (scripts 22 / 32 / 27 / 31 over the 22
Table 1 settings, Šidák any-rule). Every argument is kept verbatim except:

* the interpreter and scripts are those of this checkout (the four analysis scripts are
  byte-identical to the ones #28 ran);
* every path under the #28 report directory is moved to ``--output``;
* the 22 report of each task gets the NOGFP settings appended (``--new MODEL CHANNEL RUN``,
  launcher-style score trees ``RUN/scores/<task>/<model>/<channel>/<batch>``).

The GFP and ALL rows can then be checked against #28's reports and Table 1
(``check_reproduction.py``, ``nogfp_table.py``). Each step is skipped when its output already
exists, so the command is resumable. Commands are written to ``OUTPUT/commands.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BATCHES = ["2024_01_23_Batch_7", "2024_02_06_Batch_8", "2025_01_27_Batch_13",
           "2025_01_28_Batch_14", "2025_03_17_Batch_15", "2025_03_17_Batch_16"]
SCRIPTS = ["22_report_clinical.py", "32_protocol_comparison.py", "27_gene_balanced_tables.py",
           "31_localization_label_metrics.py"]


def rebase(command: list[str], old_out: str, new_out: str, python: str) -> list[str]:
    """Same arguments, this checkout's interpreter and script, outputs moved from old_out to new_out."""
    at = next(i for i, part in enumerate(command) if Path(part).name in SCRIPTS)
    head = [python, *command[1:at], str(ROOT / "pipeline/reports" / Path(command[at]).name)]
    return head + [p.replace(old_out, new_out, 1) if p.startswith(old_out) else p for p in command[at + 1:]]


def add_settings(command: list[str], new: list[list[str]]) -> list[str]:
    task = command[command.index("--task") + 1]
    present = [command[i + 1:i + 3] for i, part in enumerate(command) if part == "--setting"]
    command = list(command)
    for model, channel, run in new:
        if [model, channel] in present:
            raise SystemExit(f"setting {model} {channel} already in the base report")
        command += ["--setting", model, channel]
        for batch in BATCHES:
            directory = Path(run) / "scores" / task / model / channel / batch
            if not (directory / "evaluation.json").is_file():
                raise SystemExit(f"missing completed evaluation {directory}")
            command += ["--completed-input", model, batch, str(directory)]
    return command


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="#28 reports/main directory (with commands.json)")
    ap.add_argument("--new", nargs=3, action="append", default=[], metavar=("MODEL", "CHANNEL", "RUN_OUTPUT"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    steps = []
    for command in json.loads((a.base / "commands.json").read_text()):
        command = rebase(command, str(a.base), str(a.output), sys.executable)
        if any(Path(p).name == "22_report_clinical.py" for p in command):
            command = add_settings(command, a.new)
        steps.append((Path(command[command.index("--output") + 1]), command))
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "commands.json").write_text(json.dumps([c for _, c in steps], indent=1) + "\n")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "CUDA_VISIBLE_DEVICES": ""}
    for target, command in steps:
        if target.exists():
            print("exists, skipped:", target, flush=True)
            continue
        print("run:", target, flush=True)
        if a.dry_run:
            continue
        with open(str(target) + ".log", "w") as log:
            code = subprocess.call(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        print("exit", code, target, flush=True)
        if code:
            return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
