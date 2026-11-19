#!/usr/bin/env python3
"""Empirical check (issue #29): slicing the processed ALL embedding == running 06 on the raw NOGFP columns.

Runs the deep-embedding route of ``pipeline/06_preprocess_profiles.py`` (steps 1-8: well
floor, NaN drop, per-plate stats, RobustMAD, zero-std drop, clip, single-pass
decorrelation) on the raw per-channel CLS embeddings with the GFP block removed, and
compares the result with the NOGFP columns of the processed ALL payload (same cells, same
order). Control annotation (step 9) only adds metadata and is not repeated.

Usage: check_embedding_preprocessing.py RAW_EMBEDDINGS PROCESSED_FEATURES OUTPUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from prot_loc_benchmark.classification.nogfp import nogfp_columns, uses_gfp  # noqa: E402
from prot_loc_benchmark.config import PREPROCESS_CC_THRESHOLD, PREPROCESS_NAN_THRESHOLD, PREPROCESS_OUTLIER_THRESHOLD  # noqa: E402
from prot_loc_benchmark.preprocessing import (  # noqa: E402
    clip_outliers, compute_plate_stats, decorrelate_features, drop_dead_features, drop_low_cell_count_wells,
    drop_nan_features, robustmad,
)
from prot_loc_benchmark.preprocessing.normalize import EMBEDDING_STD_EPSILON  # noqa: E402

KEY = ["Metadata_Plate", "Metadata_Well", "Metadata_ImageNumber", "Metadata_ObjectNumber"]


def main() -> None:
    raw_path, processed_path, output = map(Path, sys.argv[1:4])
    names = pl.scan_parquet(raw_path).collect_schema().names()
    meta = [c for c in names if c.startswith("Metadata_")]
    features = [c for c in names if not c.startswith("Metadata_")]
    keep = nogfp_columns(features)
    lf = pl.scan_parquet(raw_path).select(meta + keep)
    if "Metadata_Well" not in meta:
        lf = lf.with_columns(pl.col("Metadata_well_position").alias("Metadata_Well"))
    lf = drop_low_cell_count_wells(lf, cc_threshold=PREPROCESS_CC_THRESHOLD)
    lf = drop_nan_features(lf, cell_threshold=PREPROCESS_NAN_THRESHOLD)
    stats = compute_plate_stats(lf)
    lf = robustmad(lf, stats)
    lf = drop_dead_features(lf, epsilon=EMBEDDING_STD_EPSILON)
    lf = clip_outliers(lf, threshold=PREPROCESS_OUTLIER_THRESHOLD)
    df = decorrelate_features(lf.collect().to_pandas(), channel_aware=False)
    rerun = pl.from_pandas(df)
    rerun_features = [c for c in rerun.columns if not c.startswith("Metadata_")]
    processed = pl.read_parquet(processed_path, columns=KEY + keep)
    result = {"raw": str(raw_path), "processed": str(processed_path), "raw_features": len(features),
              "gfp_removed": sum(map(uses_gfp, features)), "nogfp_features": len(keep),
              "rerun_features": len(rerun_features), "rerun_rows": rerun.height, "processed_rows": processed.height,
              "same_feature_list": rerun_features == keep}
    same_cells = rerun.select(KEY).equals(processed.select(KEY))
    result["same_cells_same_order"] = same_cells
    if same_cells and result["same_feature_list"]:
        a = rerun.select(keep).to_numpy()
        b = processed.select(keep).to_numpy()
        result["max_abs_diff"] = float(np.max(np.abs(a - b)))
        result["exactly_equal"] = bool(np.array_equal(a, b))
    result["pass"] = bool(same_cells and result["same_feature_list"] and result.get("max_abs_diff", 1) <= 1e-6)
    output.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    raise SystemExit(0 if result["pass"] else 1)


if __name__ == "__main__":
    main()
