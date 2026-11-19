"""Intensity matching of reference and variant cells (issue #4, plan 6b).

``match_intensity_multichannel`` is ported unchanged from the original
pipeline (``src/prot_loc_benchmark/classification/intensity_matching.py`` of
the old repository, used by ``09b_classify_cellprofiler_intensity_adj.py``).
It keeps cells inside the per-column reference/variant quantile overlap
window, jointly across columns (AND), with a cascade of windows, a minimum
cell count per side and a ratio cap enforced by seeded subsampling.

The rest of this module applies that selection as a pure cell-subset
operation, by cell identity, to any representation:

* ``IntensityMatcher`` holds pre-declared parameters (from
  ``configs/rebuttal_b/intensity-matching.json``) and returns a boolean keep
  mask in the caller's row order. Features are never touched or
  re-normalized; rows are only kept or dropped.
* ``attach_intensity`` joins the per-cell plate-normalized CellProfiler
  intensities onto a representation's cells by physical cell identity.
  Cells without an intensity value cannot be matched and are never kept.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

logger = logging.getLogger(__name__)

# Physical cell identity shared by every released representation.
INTENSITY_KEY = ["Metadata_Plate", "Metadata_well_position", "Metadata_ImageNumber", "Metadata_ObjectNumber"]
INTENSITY_PREFIX = "_intensity_"
_ROW = "_intensity_row"


def match_intensity_multichannel(
    df: pl.DataFrame,
    match_cols: list[str],
    cascade: list[tuple[float, float]],
    min_cells: int = 20,
    max_ratio: float = 3.0,
) -> tuple[pl.DataFrame, dict] | None:
    """Match ref and var cells in df to the per-column ref↔var overlap window.

    Algorithm (joint quantile box, intersection / AND across columns):
      For each (low_q, high_q) in cascade:
        For each col in match_cols:
          Compute ref[col] and var[col] quantiles at (low_q, high_q).
          overlap = [max(ref_low, var_low), min(ref_high, var_high)]
          If overlap is empty, fail this cascade step.
          Build a per-column keep-mask over ALL cells in df.
        Combine per-column masks via AND to get the joint keep-mask.
        Apply it. If the surviving ref or var count is below min_cells,
        try the next cascade step. Otherwise subsample the larger group
        if needed (ratio cap) and return.
      If no cascade step succeeds, return None.

    ``df`` has a ``Label`` column (1=ref, 0=var) and every column in
    ``match_cols``. Returns ``(matched_df, audit_dict)`` or None. Audit keys:
    cascade_step, window, per_col_windows, n_ref_before, n_ref_after,
    n_var_before, n_var_after.
    """
    ref_mask_all = df["Label"] == 1
    var_mask_all = df["Label"] == 0
    n_ref_before = int(ref_mask_all.sum())
    n_var_before = int(var_mask_all.sum())

    if n_ref_before < min_cells or n_var_before < min_cells:
        return None

    ref_df = df.filter(ref_mask_all)
    var_df = df.filter(var_mask_all)

    for col in match_cols:
        if col not in df.columns:
            logger.warning("match_intensity_multichannel: column %s not in df", col)
            return None

    for cascade_step, (low_q, high_q) in enumerate(cascade):
        per_col_windows: dict[str, tuple[float, float]] = {}
        per_col_masks: list[np.ndarray] = []
        step_failed = False

        for col in match_cols:
            ref_vals = ref_df[col].to_numpy()
            var_vals = var_df[col].to_numpy()

            ref_low, ref_high = np.nanquantile(ref_vals, [low_q, high_q])
            var_low, var_high = np.nanquantile(var_vals, [low_q, high_q])

            overlap_low = max(ref_low, var_low)
            overlap_high = min(ref_high, var_high)

            if overlap_low >= overlap_high:
                step_failed = True
                break

            per_col_windows[col] = (float(overlap_low), float(overlap_high))
            col_vals = df[col].to_numpy()
            per_col_masks.append(
                (col_vals >= overlap_low) & (col_vals <= overlap_high)
            )

        if step_failed:
            continue

        joint_mask = np.logical_and.reduce(per_col_masks)
        matched = df.filter(pl.Series(joint_mask))
        n_ref_after = int((matched["Label"] == 1).sum())
        n_var_after = int((matched["Label"] == 0).sum())

        if n_ref_after < min_cells or n_var_after < min_cells:
            continue

        # Subsample larger group if imbalance exceeds max_ratio
        if n_ref_after > n_var_after * max_ratio:
            target = int(n_var_after * max_ratio)
            ref_sub = matched.filter(pl.col("Label") == 1).sample(n=target, seed=42)
            var_sub = matched.filter(pl.col("Label") == 0)
            matched = pl.concat([ref_sub, var_sub])
            n_ref_after = target
        elif n_var_after > n_ref_after * max_ratio:
            target = int(n_ref_after * max_ratio)
            var_sub = matched.filter(pl.col("Label") == 0).sample(n=target, seed=42)
            ref_sub = matched.filter(pl.col("Label") == 1)
            matched = pl.concat([ref_sub, var_sub])
            n_var_after = target

        audit = {
            "cascade_step": cascade_step,
            "window": (low_q, high_q),
            "per_col_windows": per_col_windows,
            "n_ref_before": n_ref_before,
            "n_ref_after": n_ref_after,
            "n_var_before": n_var_before,
            "n_var_after": n_var_after,
        }
        logger.debug(
            "intensity match (cascade %d, window (%.2f, %.2f)): "
            "ref %d→%d, var %d→%d on %s",
            cascade_step, low_q, high_q,
            n_ref_before, n_ref_after, n_var_before, n_var_after,
            match_cols,
        )
        return matched, audit

    logger.debug(
        "intensity match failed: no cascade step yielded ≥%d cells per side "
        "(ref=%d, var=%d, cols=%s)",
        min_cells, n_ref_before, n_var_before, match_cols,
    )
    return None


@dataclass(frozen=True)
class IntensityMatcher:
    """Pre-declared matching parameters for one matching mode."""

    mode: str
    columns: tuple[str, ...]
    cascade: tuple[tuple[float, float], ...]
    min_cells: int = 20
    max_ratio: float = 3.0
    size_control: bool = False
    seed: int = 42

    @property
    def match_columns(self) -> list[str]:
        return [INTENSITY_PREFIX + c for c in self.columns]

    @classmethod
    def from_config(cls, path: str | Path, mode: str) -> "IntensityMatcher":
        config = json.loads(Path(path).read_text())
        if config.get("schema_version") != 1:
            raise ValueError("Intensity matching config needs schema_version=1")
        if mode not in config.get("modes", {}):
            raise ValueError(f"Undeclared intensity matching mode {mode!r}")
        spec = config["modes"][mode]
        cascade = tuple((float(lo), float(hi)) for lo, hi in spec["cascade"])
        if not spec["columns"] or any(not 0 <= lo < hi <= 1 for lo, hi in cascade) or not cascade:
            raise ValueError("Declare columns and a nonempty cascade of 0<=low<high<=1 windows")
        return cls(mode=mode, columns=tuple(spec["columns"]), cascade=cascade,
                   min_cells=int(spec["min_cells"]), max_ratio=float(spec["max_ratio"]),
                   size_control=bool(spec.get("size_control", False)), seed=int(config.get("subsampling_seed", 42)))

    def keep_mask(self, df: pl.DataFrame) -> tuple[np.ndarray | None, dict]:
        """Boolean keep mask over ``df`` rows (``Label`` 1=ref, 0=var), in row order.

        Cells with a missing intensity value are never kept (they are removed
        before quantiles are computed and recorded in the audit). Returns
        ``(None, audit)`` when no cascade step succeeds.
        """
        cols = self.match_columns
        missing = df.select(pl.any_horizontal([pl.col(c).is_null() | pl.col(c).is_nan() for c in cols])).to_series()
        work = df.select("Label", *cols).with_row_index(_ROW).filter(~missing)
        audit = {"n_ref_input": int((df["Label"] == 1).sum()), "n_var_input": int((df["Label"] == 0).sum()),
                 "n_missing_intensity": int(missing.sum())}
        result = match_intensity_multichannel(work, cols, list(self.cascade), self.min_cells, self.max_ratio)
        if result is None:
            audit["status"] = "match_failed"
            return None, audit
        matched, info = result
        mask = np.zeros(df.height, dtype=bool)
        if self.size_control:
            # Size control: keep as many reference and variant cells as the intensity
            # match keeps, drawn at random (seeded) from the same eligible cells,
            # ignoring intensity. Separates intensity matching from cell-count loss.
            rng = np.random.default_rng(self.seed)
            labels, rows = work["Label"].to_numpy(), work[_ROW].to_numpy()
            for label, n in [(1, info["n_ref_after"]), (0, info["n_var_after"])]:
                mask[rng.choice(rows[labels == label], size=n, replace=False)] = True
        else:
            mask[matched[_ROW].to_numpy()] = True
        audit.update(status="ok", size_control=self.size_control, cascade_step=info["cascade_step"], window=list(info["window"]),
                     per_col_windows={c[len(INTENSITY_PREFIX):]: list(w) for c, w in info["per_col_windows"].items()},
                     n_ref_kept=info["n_ref_after"], n_var_kept=info["n_var_after"])
        return mask, audit

    def apply(self, df: pl.DataFrame) -> tuple[pl.DataFrame | None, dict]:
        mask, audit = self.keep_mask(df)
        return (None if mask is None else df.filter(pl.Series(mask))), audit


def load_intensity_table(path: str | Path, columns: list[str] | tuple[str, ...]) -> pl.DataFrame:
    table = pl.read_parquet(path, columns=[*INTENSITY_KEY, *columns])
    if table.select(INTENSITY_KEY).is_duplicated().any():
        raise ValueError("Intensity table has duplicate cell identities")
    return table.rename({c: INTENSITY_PREFIX + c for c in columns})


def attach_intensity(frame: pl.DataFrame, table: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Left-join intensity columns by physical identity, preserving row order and count."""
    added = [c for c in table.columns if c.startswith(INTENSITY_PREFIX)]
    if set(added) & set(frame.columns):
        raise ValueError("Frame already carries intensity columns")
    keyed = table.with_columns(*(pl.col(k).cast(frame.schema[k]) for k in INTENSITY_KEY))
    joined = frame.join(keyed, on=INTENSITY_KEY, how="left", maintain_order="left")
    if joined.height != frame.height:
        raise ValueError("Intensity join changed the number of cells")
    covered = int(joined.select(pl.all_horizontal([pl.col(c).is_not_null() for c in added])).to_series().sum())
    return joined, {"cells": frame.height, "cells_with_intensity": covered, "cells_without_intensity": frame.height - covered}
