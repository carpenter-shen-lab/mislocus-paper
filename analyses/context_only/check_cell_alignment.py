#!/usr/bin/env python3
"""Check (issue #29) that each NOGFP evaluation scored exactly the cells of the matching ALL evaluation.

Compares the evaluators' admission receipts (``evaluation.json`` -> ``feature_validation``):
payload hash, row count, ordered cell-ID hash (sha256 over the physical identities in
file order), plates/wells/fields, alleles and control-role counts; and checks that the
NOGFP receipt declares only non-GFP columns.

Usage: check_cell_alignment.py OUTPUT_JSON TASK NOGFP_SCORES_ROOT MODEL=ALL_SCORES_ROOT [MODEL=ALL_SCORES_ROOT ...]
(score roots are ``<run>/scores/<task>``; the ALL tree is ``<root>/<model>/ALL/<batch>``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BATCHES = ["2024_01_23_Batch_7", "2024_02_06_Batch_8", "2025_01_27_Batch_13",
           "2025_01_28_Batch_14", "2025_03_17_Batch_15", "2025_03_17_Batch_16"]
SAME = ["features_sha256", "rows", "ordered_cell_ids_sha256", "physical_plates", "physical_wells", "fields_of_view",
        "proteins", "alleles", "role_counts", "batches"]


def main() -> None:
    output, task, nogfp_root, *pairs = sys.argv[1:]
    rows, failures = [], 0
    for pair in pairs:
        model, all_root = pair.split("=", 1)
        for batch in BATCHES:
            n = json.loads((Path(nogfp_root) / model / "NOGFP" / batch / "evaluation.json").read_text())
            a = json.loads((Path(all_root) / model / "ALL" / batch / "evaluation.json").read_text())
            nv, av = n["feature_validation"], a["feature_validation"]
            mismatched = [k for k in SAME if nv[k] != av[k]]
            columns = n["channels"]["NOGFP"]
            gfp_cols = [c for c in columns if "gfp" in c.lower()]
            ok = not mismatched and not gfp_cols and list(n["channels"]) == ["NOGFP"]
            failures += not ok
            rows.append(dict(task=task, model=model, batch=batch, ok=ok, mismatched=mismatched, gfp_columns=gfp_cols,
                             rows=nv["rows"], ordered_cell_ids_sha256=nv["ordered_cell_ids_sha256"],
                             features_all=av["features"], features_nogfp=len(columns)))
    Path(output).write_text(json.dumps({"failures": failures, "checks": rows}, indent=1) + "\n")
    for r in rows:
        print(r["task"], r["model"], r["batch"], "ok" if r["ok"] else f"FAIL {r['mismatched']} {r['gfp_columns'][:3]}",
              r["rows"], r["features_all"], "->", r["features_nogfp"])
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
