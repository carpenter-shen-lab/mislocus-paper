#!/usr/bin/env python3
"""Condense the step-0 receipts (coverage + crop checksums) into a small committed evidence file."""
import argparse
import hashlib
import json
from pathlib import Path


def h(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coverage", type=Path, required=True)
    ap.add_argument("--crop-checksums", type=Path, required=True)
    ap.add_argument("--released-root", required=True)
    ap.add_argument("--run002-download-receipt", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    cov = json.loads(a.coverage.read_text())
    crc = json.loads(a.crop_checksums.read_text())
    out = {
        "issue": "the analysis repository#4",
        "step": "0 input checks",
        "passed": bool(cov["passed"] and crc["passed"]),
        "receipts": {
            "coverage": {"path": str(a.coverage), "sha256": h(a.coverage)},
            "crop_checksums": {"path": str(a.crop_checksums), "sha256": h(a.crop_checksums)},
        },
        "released_features": {
            "root": a.released_root,
            "revision": "74f63113a76b4a832285da308f3df2932266e456",
            "integrity": "sizes/row counts checked here against configs/analysis/inputs.json; "
                         "SHA256 verified by the run-002 download receipt",
            "run002_download_receipt": str(a.run002_download_receipt),
            "run002_download_receipt_sha256": h(a.run002_download_receipt),
        },
        "crops": {k: crc[k] for k in ["crops_root", "extraction_json_sha256", "files_listed", "files_checked",
                                      "bytes_checked", "ok", "mismatch", "missing", "passed"]}
                 | {"unlisted_on_disk": len(crc["unlisted_on_disk"])},
        "cell_key": cov["key"],
        "batches": {},
    }
    for b, v in cov["batches"].items():
        out["batches"][b] = {
            "crop_cells": v["crops"]["cells"],
            "crop_alleles": v["crops"]["alleles"],
            "crop_duplicate_keys": v["crops"]["duplicate_keys"],
            "npy_shape_problems": len(v["crops"]["npy_problems"]),
            "released": {r: {"rows": e["rows"], "missing_from_crops": e["missing_from_crops"],
                             "crop_cells_not_released": e["crops_not_released"],
                             "size_matches_pin": e["size_matches_pin"]}
                         for r, e in v["released"].items()},
            "raw_embeddings": {n: {"rows": e["rows"], "sha256": e.get("sha256"),
                                   "sha256_matches_extraction_receipt": e.get("sha256_matches_receipt"),
                                   "s42_stage_input_pin_matches": e.get("stage_input_pin_matches"),
                                   "released_cells_missing": sum(e["released_cells_missing"].values())}
                               for n, e in v["raw"].items()},
            "raw_ordered_cell_ids_equal_to_s42_vit": v["raw_ordered_cell_ids_equal_to_s42_vit"],
        }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=1) + "\n")
    print(out["passed"])


if __name__ == "__main__":
    main()
