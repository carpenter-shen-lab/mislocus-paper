#!/usr/bin/env python3
"""Issue #4 step 0: cell-identity coverage between crops, released features and raw embeddings.

Read-only. For every batch it checks that

* every released cell (all seven released representations) has a crop with the
  same ``(Plate, Well, ImageNumber, ObjectNumber)``;
* each crop ``*.npy`` has as many arrays as its ``metadata.parquet`` has rows;
* the frozen 4ch raw embeddings (ViT and MAE) list exactly the same ordered cell
  IDs as the fine-tuned s42 raw embeddings, and cover every released cell;
* the raw embedding files match the SHA256 recorded in their extraction receipts
  (optional ``--hash-raw``; s42 files are also checked against the preprocessing
  ``stage.json`` input pins).

Writes a JSON summary. Exit code 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

BATCHES = [
    "2024_01_23_Batch_7",
    "2024_02_06_Batch_8",
    "2025_01_27_Batch_13",
    "2025_01_28_Batch_14",
    "2025_03_17_Batch_15",
    "2025_03_17_Batch_16",
]
RELEASED_REPS = [
    "cellprofiler",
    "cytoself",
    "morphem",
    "subcell_finetuned_mae",
    "subcell_finetuned_vit",
    "subcell_portable_rbg_mae",
    "subcell_portable_rbg_vit",
]
KEY = ["Metadata_Plate", "Metadata_Well", "Metadata_ImageNumber", "Metadata_ObjectNumber"]
CHANNELS = ("agp", "dna", "gfp", "mito")


def sha256_file(path: Path, chunk: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def keys_from_parquet(path: Path, extra: list[str] | None = None) -> pl.DataFrame:
    cols = KEY + (extra or [])
    df = pl.read_parquet(path, columns=cols)
    return df.with_columns(
        pl.col("Metadata_Plate").cast(pl.Utf8),
        pl.col("Metadata_Well").cast(pl.Utf8),
        pl.col("Metadata_ImageNumber").cast(pl.Int64),
        pl.col("Metadata_ObjectNumber").cast(pl.Int64),
    )


def npy_rows(path: Path) -> tuple[int, tuple, str]:
    with open(path, "rb") as fh:
        version = np.lib.format.read_magic(fh)
        shape, _fortran, dtype = np.lib.format._read_array_header(fh, version)
    return shape[0], tuple(shape), str(dtype)


def crop_keys(crops: Path, batch: str) -> tuple[pl.DataFrame, list[dict]]:
    frames, problems = [], []
    for gdir in sorted(p for p in (crops / batch).iterdir() if p.is_dir()):
        md = keys_from_parquet(gdir / "metadata.parquet")
        n = md.height
        for ch in CHANNELS:
            rows, shape, dtype = npy_rows(gdir / f"{ch}.npy")
            if rows != n or shape[1:] != (128, 128) or dtype != "uint16":
                problems.append({"dir": str(gdir.relative_to(crops)), "channel": ch,
                                 "metadata_rows": n, "npy_shape": list(shape), "dtype": dtype})
        frames.append(md.with_columns(pl.lit(gdir.name).alias("crop_dir")))
    return pl.concat(frames), problems


def anti(a: pl.DataFrame, b: pl.DataFrame) -> int:
    return a.select(KEY).join(b.select(KEY), on=KEY, how="anti").height


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--released", type=Path, required=True, help="dir holding representations/<rep>/<batch>/features.parquet")
    ap.add_argument("--frozen-export", type=Path, required=True)
    ap.add_argument("--s42-export", type=Path, required=True)
    ap.add_argument("--s42-lineage", type=Path, required=True, help="downstream-s42-all-v2 analysis root")
    ap.add_argument("--inputs-manifest", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--hash-raw", action="store_true")
    ap.add_argument("--batches", nargs="*", default=BATCHES)
    args = ap.parse_args()

    manifest = json.loads(args.inputs_manifest.read_text())
    pinned = {f["path"]: f for f in manifest["features"]}
    raw_sets = {
        "frozen_rybg_vit": args.frozen_export / "subcell_frozen_rybg_v2_vit",
        "frozen_rybg_mae": args.frozen_export / "subcell_frozen_rybg_v2_mae",
        "finetuned_s42_vit": args.s42_export / "subcell_allele_rybg_v2_vit_s42",
        "finetuned_s42_mae": args.s42_export / "subcell_allele_rybg_v2_mae_s42",
    }
    lineage_dirs = {
        "finetuned_s42_vit": args.s42_lineage / "interim" / "subcell_allele_rybg_v2_vit_s42",
        "finetuned_s42_mae": args.s42_lineage / "interim" / "subcell_allele_rybg_v2_mae_s42",
    }
    receipts = {k: json.loads((v / "extraction.json").read_text()) for k, v in raw_sets.items()}

    out: dict = {"batches": {}, "key": KEY, "passed": True, "failures": []}
    t0 = time.time()
    for batch in args.batches:
        b: dict = {}
        crops, crop_problems = crop_keys(args.crops, batch)
        dup = crops.select(KEY).is_duplicated().sum()
        b["crops"] = {"cells": crops.height, "alleles": crops["crop_dir"].n_unique(),
                      "duplicate_keys": int(dup), "npy_problems": crop_problems}
        if dup or crop_problems:
            out["failures"].append(f"{batch}: crops duplicates={dup} npy_problems={len(crop_problems)}")

        released = {}
        for rep in RELEASED_REPS:
            rel = f"representations/{rep}/{batch}/features.parquet"
            path = args.released / rel
            df = keys_from_parquet(path)
            released[rep] = df
            d = int(df.select(KEY).is_duplicated().sum())
            missing = anti(df, crops)
            entry = {"rows": df.height, "pinned_rows": pinned[rel]["rows"],
                     "size_matches_pin": path.stat().st_size == pinned[rel]["size"],
                     "duplicate_keys": d, "missing_from_crops": missing,
                     "crops_not_released": anti(crops, df)}
            b.setdefault("released", {})[rep] = entry
            if missing or d or df.height != pinned[rel]["rows"] or not entry["size_matches_pin"]:
                out["failures"].append(f"{batch}/{rep}: {entry}")

        raw_ids = {}
        for name, root in raw_sets.items():
            path = root / batch / "embeddings.parquet"
            df = keys_from_parquet(path, extra=["Metadata_CellID"])
            raw_ids[name] = df
            rec = receipts[name]["outputs"][batch]
            entry = {"rows": df.height, "receipt_cells": rec["cells"],
                     "receipt_sha256": rec["sha256"],
                     "duplicate_keys": int(df.select(KEY).is_duplicated().sum()),
                     "missing_from_crops": anti(df, crops),
                     "features": len([c for c in pq.read_schema(path).names if not c.startswith("Metadata_")])}
            for rep in RELEASED_REPS:
                entry.setdefault("released_cells_missing", {})[rep] = anti(released[rep], df)
            if args.hash_raw:
                entry["sha256"] = sha256_file(path)
                entry["sha256_matches_receipt"] = entry["sha256"] == rec["sha256"]
                if name in lineage_dirs:
                    stage = json.loads((lineage_dirs[name] / batch / "stage.json").read_text())
                    pins = {k: v for k, v in stage["inputs"].items() if k.endswith(f"{batch}/embeddings.parquet")}
                    entry["stage_input_pin_matches"] = list(pins.values()) == [entry["sha256"]]
            b.setdefault("raw", {})[name] = entry
            bad = (entry["rows"] != rec["cells"] or entry["duplicate_keys"] or entry["missing_from_crops"]
                   or any(entry["released_cells_missing"].values())
                   or entry.get("sha256_matches_receipt") is False
                   or entry.get("stage_input_pin_matches") is False)
            if bad:
                out["failures"].append(f"{batch}/raw/{name}: {entry}")

        ref = raw_ids["finetuned_s42_vit"]["Metadata_CellID"]
        same_order = {n: bool(df["Metadata_CellID"].equals(ref)) for n, df in raw_ids.items()}
        b["raw_ordered_cell_ids_equal_to_s42_vit"] = same_order
        if not all(same_order.values()):
            out["failures"].append(f"{batch}: raw ordered IDs differ {same_order}")
        out["batches"][batch] = b
        print(f"{batch} done ({time.time()-t0:.0f}s); failures so far: {len(out['failures'])}", flush=True)

    out["passed"] = not out["failures"]
    out["seconds"] = round(time.time() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"passed": out["passed"], "failures": out["failures"][:20]}, indent=1))
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
