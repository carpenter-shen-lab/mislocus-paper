#!/usr/bin/env python3
"""Check that adding the NOGFP settings leaves every existing row of #9's final-002 reports unchanged.

For each table in the report trees (22 reports, 32 comparison, 27 gene-balanced, 31 label
metrics), the rows of the new tree whose setting is not new are compared with the old tree,
cell by cell (floats exactly, then within 1e-12). Columns that by definition depend on the
set of compared settings are reported separately and not counted as failures: ranks,
gaps to the best other setting, P(top-k), and Benjamini-Hochberg q-values and family sizes taken across
settings.

Usage: check_reproduction.py OLD_ROOT NEW_ROOT OUTPUT_JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import polars as pl

TABLES = ["xgb/allele_summary.parquet", "xgb/hit-rate-table.csv", "xgb/binary-statistics.csv",
          "xgb/continuous-statistics.csv", "xgb/shared_mask.parquet", "xgb/denominators.parquet",
          "pa/allele_summary.parquet", "pa/hit-rate-table.csv", "pa/binary-statistics.csv",
          "pa/continuous-statistics.csv", "pa/shared_mask.parquet", "pa/denominators.parquet",
          "comparison/hit-rates.csv", "comparison/clinvar.csv", "comparison/author-labels.csv",
          "comparison/control-validation.csv", "comparison/score-summary.csv", "comparison/coverage.csv",
          "comparison/calls.parquet", "comparison/control-logo.csv",
          "gene-balanced/balanced-metrics.csv", "gene-balanced/clinical-within-gene.csv",
          "gene-balanced/clinical-balanced.csv", "gene-balanced/alleles-per-gene.csv",
          "gene-balanced/imbalance-summary.csv",
          "label-metrics/label-metrics.csv"]
SET_DEPENDENT = ("rank", "gap_to_best_other", "gap_ci_low", "gap_ci_high", "p_top1", "p_top3", "_q", "q_value", "family_size")


def load(path: Path) -> pl.DataFrame:
    return pl.read_parquet(path) if path.suffix == ".parquet" else pl.read_csv(path, infer_schema_length=None)


def main() -> None:
    old_root, new_root, output = map(Path, sys.argv[1:4])
    result, failures = {}, 0
    for name in TABLES:
        old_path, new_path = old_root / name, new_root / name
        if not old_path.exists():
            result[name] = {"status": "absent in old tree"}
            continue
        if not new_path.exists():
            result[name] = {"status": "MISSING in new tree"}
            failures += 1
            continue
        old, new = load(old_path), load(new_path)
        if "channel" in new.columns:
            new = new.filter(pl.col("channel") != "NOGFP")
        entry = {"rows_old": old.height, "rows_new_existing": new.height}
        if set(old.columns) != set(new.columns) or old.height != new.height:
            entry["status"] = "shape differs"
            failures += 1
            result[name] = entry
            continue
        key = [c for c in old.columns if old[c].dtype in (pl.String, pl.Boolean, pl.Int64, pl.UInt32, pl.Int32)
               and not any(t in c for t in SET_DEPENDENT)]
        old_s, new_s = old.sort(key, nulls_last=True), new.select(old.columns).sort(key, nulls_last=True)
        exact, differing, set_dependent = [], [], []
        for c in old.columns:
            a, b = old_s[c], new_s[c]
            same = a.equals(b)
            if not same and a.dtype.is_float():
                both_nan = (a.is_nan() & b.is_nan()).fill_null(False)
                close = ((a - b).abs() <= 1e-12).fill_null(False) | both_nan
                same = bool((close | (a.is_null() & b.is_null())).all()) and a.is_null().equals(b.is_null())
                if same and not bool(((a == b).fill_null(False) | both_nan | (a.is_null() & b.is_null())).all()):
                    entry.setdefault("float_noise_columns", {})[c] = float((a - b).abs().filter(~both_nan).max())
            if same:
                exact.append(c)
            elif any(t in c for t in SET_DEPENDENT):
                set_dependent.append(c)
            else:
                differing.append(c)
        entry.update(status="identical" if not differing else "DIFFERS", differing_columns=differing,
                     set_dependent_columns_changed=set_dependent, columns_compared=len(old.columns))
        failures += bool(differing)
        result[name] = entry
    summary = {"old_root": str(old_root), "new_root": str(new_root), "failures": failures, "tables": result}
    output.write_text(json.dumps(summary, indent=1) + "\n")
    for name, entry in result.items():
        print(f"{entry['status']:>18}  {name}  {entry.get('differing_columns', '')} {entry.get('set_dependent_columns_changed', '')}")
    raise SystemExit(1 if failures else 0)


if __name__ == "__main__":
    main()
