#!/usr/bin/env python3
"""Condense per-batch parity comparisons into evidence/issue-4/preprocessing-parity.json."""
import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate-dir", type=Path, required=True)
    ap.add_argument("--lineage-stage-example", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    stage = json.loads(a.lineage_stage_example.read_text())
    out = {"issue": "the analysis repository#4 plan 1 preprocessing-parity gate",
           "procedure": "pipeline/06_preprocess_profiles.py --representation subcell_finetuned_{vit,mae} on the s42 raw "
                        "embeddings (deep-embedding route, repo defaults: well_min_cells 20, NaN threshold 100, "
                        "per-plate RobustMAD fit on all retained cells, zero-std drop 1e-6, clip 100, "
                        "single-pass Pearson 0.9 decorrelation), compared with the released features.parquet",
           "lineage_parameters": stage["parameters"], "lineage_code_sha256": stage["code_sha256"],
           "results": {}}
    for p in sorted(a.gate_dir.glob("subcell_finetuned_*.json")):
        d = json.loads(p.read_text())
        out["results"][p.stem] = {k: d[k] for k in ["new_sha256", "released_sha256", "released_matches_pin",
                                                    "byte_identical", "rows", "max_abs_diff",
                                                    "numerically_identical"]} | {
            "receipt_sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    r = out["results"].values()
    out["n"] = len(out["results"])
    out["passed"] = out["n"] == 12 and all(x["byte_identical"] and x["released_matches_pin"] for x in r)
    a.output.write_text(json.dumps(out, indent=1) + "\n")
    print(out["n"], out["passed"])


if __name__ == "__main__":
    main()
