#!/usr/bin/env python3
"""Compare a regenerated ``features.parquet`` against a released (pinned) one.

Reports file SHA256s, schema/column order, row order and cell-ID equality, and
the numerical difference of every feature after joining on the cell key.
Read-only for both inputs. Exit 0 only when the two files are numerically
identical (same cells, same ordered columns, max |diff| == 0, identical metadata).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

KEY = ["Metadata_Plate", "Metadata_Well", "Metadata_ImageNumber", "Metadata_ObjectNumber"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(16 << 20):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--released", type=Path, required=True)
    ap.add_argument("--expected-sha256", help="pinned SHA256 of the released file")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    out: dict = {"new": str(args.new), "released": str(args.released)}
    out["new_sha256"] = sha256_file(args.new)
    out["released_sha256"] = sha256_file(args.released)
    if args.expected_sha256:
        out["released_matches_pin"] = out["released_sha256"] == args.expected_sha256
    out["byte_identical"] = out["new_sha256"] == out["released_sha256"]

    a = pl.read_parquet(args.new)
    b = pl.read_parquet(args.released)
    out["rows"] = {"new": a.height, "released": b.height}
    out["columns_equal_ordered"] = a.columns == b.columns
    out["columns_equal_set"] = set(a.columns) == set(b.columns)
    out["only_in_new"] = sorted(set(a.columns) - set(b.columns))[:50]
    out["only_in_released"] = sorted(set(b.columns) - set(a.columns))[:50]
    out["dtypes_equal"] = {c: str(a.schema[c]) for c in a.columns} == {c: str(b.schema[c]) for c in b.columns}
    out["row_order_equal"] = a.height == b.height and a.select(KEY).equals(b.select(KEY))
    out["frame_equal"] = a.equals(b)

    feats = [c for c in b.columns if not c.startswith("Metadata_") and c in a.columns]
    meta = [c for c in b.columns if c.startswith("Metadata_") and c in a.columns]
    j = b.select(KEY + feats).join(a.select(KEY + feats), on=KEY, how="full", suffix="__new", coalesce=True)
    missing_new = j.filter(pl.col(feats[0] + "__new").is_null()).height
    missing_rel = j.filter(pl.col(feats[0]).is_null()).height
    out["cells_only_in_released"] = missing_new
    out["cells_only_in_new"] = missing_rel
    jj = j.drop_nulls()
    x = jj.select(feats).to_numpy()
    y = jj.select([f + "__new" for f in feats]).to_numpy()
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    out["aligned_cells"] = int(jj.height)
    out["max_abs_diff"] = float(d.max()) if d.size else None
    out["n_values_different"] = int((d > 0).sum())
    out["max_abs_released"] = float(np.abs(x).max()) if x.size else None
    if d.size and d.max() > 0:
        per = d.max(axis=0)
        worst = np.argsort(per)[::-1][:10]
        out["worst_features"] = {feats[i]: float(per[i]) for i in worst}

    mj = b.select(meta).join(a.select(meta), on=KEY, how="inner", suffix="__new")
    meta_diff = {}
    for c in meta:
        if c in KEY:
            continue
        neq = mj.filter(pl.col(c).ne_missing(pl.col(c + "__new"))).height
        if neq:
            meta_diff[c] = neq
    out["metadata_value_differences"] = meta_diff
    out["numerically_identical"] = bool(
        out["columns_equal_set"] and missing_new == 0 and missing_rel == 0
        and out["n_values_different"] == 0 and not meta_diff
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0 if out["numerically_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
