#!/usr/bin/env python3
"""Per-cell CellProfiler intensity table and join coverage (issue #4, plan 6b).

Reads the rebuilt CellProfiler ``normalized.parquet`` (per-plate RobustMAD,
clipped, from the repository's 06 CellProfiler route) and ``profiles.parquet``
(raw CellProfiler measurements) for one batch, and writes

* ``intensity.parquet``: one row per cell keyed by Metadata_Plate,
  Metadata_well_position, Metadata_ImageNumber, Metadata_ObjectNumber with the
  plate-normalized ``Cells_Intensity_MeanIntensity_{GFP,DNA,AGP,Mito}`` used
  for matching and the raw values (``raw_`` prefix) for reporting;
* ``coverage.json``: for every released representation of the batch, how many
  of its cells receive an intensity value through that key.

Released features are only read for their identity columns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

CHANNELS = ["GFP", "DNA", "AGP", "Mito"]
COLUMNS = [f"Cells_Intensity_MeanIntensity_{c}" for c in CHANNELS]
KEY = ["Metadata_Plate", "Metadata_well_position", "Metadata_ImageNumber", "Metadata_ObjectNumber"]
SOURCE_KEY = ["Metadata_Plate", "Metadata_Well", "Metadata_ImageNumber", "Metadata_ObjectNumber"]


def sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def keys_of(path: Path) -> pl.DataFrame:
    names = pl.scan_parquet(path).collect_schema().names()
    well = "Metadata_well_position" if "Metadata_well_position" in names else "Metadata_Well"
    return (pl.scan_parquet(path).select("Metadata_Plate", pl.col(well).alias("Metadata_well_position"),
                                         "Metadata_ImageNumber", "Metadata_ObjectNumber").collect())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--cellprofiler-dir", type=Path, required=True, help="<dir>/<batch>/{normalized,profiles}.parquet")
    ap.add_argument("--released-root", type=Path, required=True, help="<root>/representations/<rep>/<batch>/features.parquet")
    ap.add_argument("--inputs", type=Path, required=True, help="configs/analysis/inputs.json")
    ap.add_argument("--output", type=Path, required=True, help="<output>/<batch>/{intensity.parquet,coverage.json}")
    a = ap.parse_args()
    src = a.cellprofiler_dir / a.batch
    norm = (pl.scan_parquet(src / "normalized.parquet").select(*SOURCE_KEY, *COLUMNS)
            .rename({"Metadata_Well": "Metadata_well_position"}).collect())
    raw = (pl.scan_parquet(src / "profiles.parquet").select(*SOURCE_KEY, *COLUMNS)
           .rename({"Metadata_Well": "Metadata_well_position", **{c: "raw_" + c for c in COLUMNS}}).collect())
    for name, frame in [("normalized", norm), ("profiles", raw)]:
        if frame.select(KEY).is_duplicated().any():
            raise ValueError(f"{name}: duplicate cell identities")
    table = norm.join(raw, on=KEY, how="left", maintain_order="left").sort(KEY)
    if table.select(["raw_" + c for c in COLUMNS]).null_count().sum_horizontal().item():
        raise ValueError("normalized cells missing from raw profiles")
    if table.select(COLUMNS).null_count().sum_horizontal().item():
        raise ValueError("null plate-normalized intensities")
    out = a.output / a.batch
    out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out / "intensity.parquet", compression="zstd")
    manifest = json.loads(a.inputs.read_text())
    keyed = table.select(KEY).with_columns(_has=pl.lit(True))
    coverage = {"batch": a.batch, "intensity_cells": table.height,
                "intensity_sha256": sha256(out / "intensity.parquet"),
                "normalized_sha256": sha256(src / "normalized.parquet"), "representations": {}}
    for entry in manifest["features"]:
        if entry["batch"] != a.batch:
            continue
        cells = keys_of(a.released_root / entry["path"])
        hit = cells.join(keyed, on=KEY, how="left")["_has"].fill_null(False)
        coverage["representations"][entry["representation"]] = {
            "path": entry["path"], "cells": cells.height, "with_intensity": int(hit.sum()),
            "without_intensity": int((~hit).sum()), "fraction": round(float(hit.mean()), 6)}
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2) + "\n")
    print(json.dumps(coverage, indent=2))


if __name__ == "__main__":
    main()
