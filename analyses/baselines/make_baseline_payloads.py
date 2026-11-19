#!/usr/bin/env python3
"""Write the intensity-only and cell-count baseline payloads (issue #9, rebuttal G).

Modelled on the original ``06b_prepare_baselines.py``. Each payload is narrow: the
released CellProfiler ``Metadata_*`` columns, unchanged and in released row order, plus
the baseline columns. Nothing is re-normalized.

* ``intensity_only``: ``Cells_Intensity_MeanIntensity_{GFP,DNA,AGP,Mito}``.
  The released CellProfiler features no longer contain these columns (feature
  selection removed them), so they come from the plan 6b intensity tables
  (``runs/issue-4/plan6b/scoring-data/intensity/<batch>/intensity.parquet``). Those
  tables hold the same plate-RobustMAD normalization as the released features
  (plan 6b gate: max_abs_diff 0 against the released cells) and are joined on
  Plate/well/ImageNumber/ObjectNumber. The released metadata is kept: the plan 6b
  rebuild relabels 1,743 ``Metadata_gene_allele`` values per batch, and those labels
  are never used here.
* ``cell_count``: ``Cells_Count_PerSite``, the number of released post-QC cells in
  the cell's imaging site (Plate, ImageNumber), broadcast to every cell of that site.
  It is the raw count. The upstream well floor (fewer than 20 cells, applied
  before the later cell-level QC) is inherited from the release; the minimum per-well
  count is recorded.

Writes ``<out>/representations/<rep>/<batch>/features.parquet`` and a
``<out>/baseline-payloads.json`` receipt (input/output sha256, row counts, coverage).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import polars as pl

BATCHES = ["2024_01_23_Batch_7", "2024_02_06_Batch_8", "2025_01_27_Batch_13",
           "2025_01_28_Batch_14", "2025_03_17_Batch_15", "2025_03_17_Batch_16"]
CHANNELS = ["GFP", "DNA", "AGP", "Mito"]
INTENSITY = [f"Cells_Intensity_MeanIntensity_{c}" for c in CHANNELS]
COUNT = "Cells_Count_PerSite"
KEY = ["Metadata_Plate", "Metadata_well_position", "Metadata_ImageNumber", "Metadata_ObjectNumber"]
SITE = ["Metadata_Plate", "Metadata_ImageNumber"]


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def intensity_payload(meta: pl.DataFrame, intensity: pl.DataFrame) -> pl.DataFrame:
    """Left-join the intensity columns onto released metadata; every cell must match once."""
    if intensity.select(KEY).is_duplicated().any():
        raise ValueError("Duplicate cell keys in the intensity table")
    joined = meta.join(intensity.select(*KEY, *INTENSITY), on=KEY, how="left", maintain_order="left")
    if joined.height != meta.height:
        raise ValueError("Intensity join changed the number of cells")
    missing = joined.select(pl.any_horizontal(pl.col(INTENSITY).is_null()).sum()).item()
    if missing:
        raise ValueError(f"{missing} released cells have no intensity row")
    if not joined.select(pl.all_horizontal(pl.col(INTENSITY).is_finite()).all()).item():
        raise ValueError("Nonfinite intensity values")
    return joined


def count_payload(meta: pl.DataFrame) -> pl.DataFrame:
    """Cells per imaging site in the released post-QC cell set, broadcast to every cell."""
    if meta.group_by(SITE).agg(pl.col("Metadata_well_position").n_unique()).select(
            (pl.col("Metadata_well_position") > 1).any()).item():
        raise ValueError("An imaging site (Plate, ImageNumber) spans more than one well")
    return meta.with_columns(pl.len().over(SITE).cast(pl.Float32).alias(COUNT))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--released-root", type=Path, required=True, help="run 002 data/ (representations/cellprofiler/<batch>)")
    ap.add_argument("--intensity-root", type=Path, required=True, help="plan 6b scoring-data/intensity")
    ap.add_argument("--output", type=Path, required=True, help="scoring data root to write into")
    ap.add_argument("--batches", nargs="+", default=BATCHES)
    a = ap.parse_args()
    receipt = {"issue": "the analysis repository#9", "intensity_columns": INTENSITY, "count_column": COUNT,
               "join_key": KEY, "site_key": SITE, "metadata": "released CellProfiler Metadata_* columns, unchanged",
               "normalization": "none added; intensity = plan 6b plate-RobustMAD values (released-equivalent), count = raw",
               "batches": {}}
    for batch in a.batches:
        released = a.released_root / "representations/cellprofiler" / batch / "features.parquet"
        intensity_path = a.intensity_root / batch / "intensity.parquet"
        names = pl.scan_parquet(released).collect_schema().names()
        meta = pl.read_parquet(released, columns=[c for c in names if c.startswith("Metadata_")])
        intensity = pl.read_parquet(intensity_path, columns=[*KEY, *INTENSITY])
        entry = {"released": str(released), "released_sha256": sha(released),
                 "intensity": str(intensity_path), "intensity_sha256": sha(intensity_path),
                 "cells": meta.height, "intensity_rows": intensity.height, "outputs": {}}
        well_counts = meta.group_by("Metadata_Plate", "Metadata_well_position").len()["len"]
        site_counts = meta.group_by(SITE).len()["len"]
        entry["well_cells"] = {"wells": well_counts.len(), "min": int(well_counts.min()), "median": float(well_counts.median()),
                               "below_20": int((well_counts < 20).sum())}
        entry["site_cells"] = {"sites": site_counts.len(), "min": int(site_counts.min()), "median": float(site_counts.median()),
                               "max": int(site_counts.max())}
        for rep, frame in [("intensity_only", intensity_payload(meta, intensity)), ("cell_count", count_payload(meta))]:
            path = a.output / "representations" / rep / batch / "features.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(path)
            frame.write_parquet(path, compression="zstd")
            entry["outputs"][rep] = {"path": str(path.relative_to(a.output)), "sha256": sha(path), "rows": frame.height,
                                     "size": path.stat().st_size,
                                     "features": INTENSITY if rep == "intensity_only" else [COUNT]}
        receipt["batches"][batch] = entry
        print(batch, entry["cells"], entry["well_cells"], entry["site_cells"], flush=True)
    out = a.output / "baseline-payloads.json"
    out.write_text(json.dumps(receipt, indent=1) + "\n")


if __name__ == "__main__":
    main()
