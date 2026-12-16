#!/usr/bin/env python3
"""
Site-level TIFF image QC — compute quality metrics and flag bad sites/wells.

Runs BEFORE manifest generation (step 03) to remove bad imaging sites
before cell crops are extracted. If ANY channel of a site fails QC,
the entire site is dropped across ALL channels (cross-channel features
would be corrupted).

Architecture:
  CPU mode: ProcessPoolExecutor — each worker loads 1 TIFF + computes 9 metrics.
  GPU was tested but is slower: the workload is I/O-bound (RAID read at 812 MB/s),
  and GPU mode is limited to ~32 I/O threads (single process) vs 128 CPU workers
  that each handle their own I/O. Benchmarked on P1T1: CPU@128w = 39s, ~348 TIFFs/s.

Outlier detection:
  Per-plate, per-channel RobustMAD (median ± k*MAD, default k=5).
  A channel is flagged if >= min_flagged_metrics (default 2) are outliers.
  A site is flagged if ANY channel is flagged.
  A well is dropped if >= 3/9 sites are flagged.

Outputs (data/interim/site_qc/{batch}/):
  site_metrics.parquet     — one row per (plate, well, site, channel), 9 metrics
  site_qc_flags.parquet    — one row per (plate, well, site), per-channel flags
  well_qc_flags.parquet    — one row per (plate, well), well verdict
  qc_summary.json          — batch-level summary

Usage:
    pixi run python pipeline/03_site_image_qc.py --batch 2025_01_27_Batch_13
    pixi run python pipeline/03_site_image_qc.py --batch 2025_01_27_Batch_13 --plate 2025_01_27_B13A7A8P1_T1 --benchmark
    pixi run python pipeline/03_site_image_qc.py  # all focus batches
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
from loguru import logger
from tqdm import tqdm

from prot_loc_benchmark.config import (
    CHANNELS,
    FOCUS_BATCHES,
    SITE_QC_DIR,
    SITE_QC_HIGH_IS_BAD,
    SITE_QC_LOW_IS_BAD,
    SITE_QC_MIN_FLAGGED_METRICS,
    SITE_QC_NUM_MAD,
    SITE_QC_WELL_DROP_THRESHOLD,
    TIFF_CHANNEL_MAP,
    get_sqlite_dir,
    resolve_images_base,
)
from prot_loc_benchmark.preprocessing.image_quality import compute_image_quality

ALL_METRIC_KEYS = SITE_QC_LOW_IS_BAD + SITE_QC_HIGH_IS_BAD


def _import_tifffile():
    try:
        import tifffile
    except ImportError as exc:
        raise ImportError(
            "tifffile is required for site image QC; install the 'raw-qc' optional extra "
            "(e.g. `pip install -e '.[raw-qc]'`)."
        ) from exc
    return tifffile


def resolve_site_qc_output_dir(batch_id: str, plate_filter: str | None = None) -> Path:
    """Return full-batch output directory, or plate-scoped subdir when --plate is set."""
    base = SITE_QC_DIR / batch_id
    return base / "plates" / plate_filter if plate_filter else base


# ── Site enumeration ─────────────────────────────────────────────────────


def _parse_well_site_from_filename(filename: str) -> tuple[str, int]:
    """Extract well (e.g. 'A01') and site (1-9) from TIFF filename.

    Filename pattern: r{row:02d}c{col:02d}f{site:02d}p01-ch{ch}sk1fk1fl1.tiff
    """
    m = re.match(r"r(\d{2})c(\d{2})f(\d{2})", filename)
    if not m:
        raise ValueError(f"Cannot parse well/site from filename: {filename}")
    row_num, col_num, site_num = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= row_num <= 16 and 1 <= col_num <= 24):
        raise ValueError(f"Row/col out of 384-well range: r{row_num}c{col_num}")
    well = chr(ord("A") + row_num - 1) + f"{col_num:02d}"
    return well, site_num


def enumerate_site_tiffs(
    batch_id: str,
    plate_filter: str | None = None,
) -> pl.DataFrame:
    """Query SQLite Image tables to enumerate all site TIFFs for a batch.

    Returns DataFrame with columns: plate, well, site, dna_tiff_path
    (one row per unique site — not per channel).
    """
    sqlite_dir = get_sqlite_dir(batch_id)
    images_base = resolve_images_base(batch_id)

    conn = duckdb.connect(":memory:")
    conn.execute("INSTALL sqlite_scanner; LOAD sqlite_scanner")

    # Find all plate directories
    plate_dirs = sorted(sqlite_dir.iterdir())
    if plate_filter:
        plate_dirs = [d for d in plate_dirs if d.name == plate_filter]

    all_rows = []

    for plate_path in plate_dirs:
        plate = plate_path.name
        sqlite_path = plate_path / f"{plate}.sqlite"
        if not sqlite_path.exists():
            logger.warning(f"  SQLite not found: {sqlite_path}, skipping")
            continue

        image_df = conn.execute(f"""
            SELECT FileName_OrigDNA, PathName_OrigDNA
            FROM sqlite_scan('{sqlite_path}', 'Image')
        """).pl()

        for row in image_df.iter_rows(named=True):
            dna_filename = row["FileName_OrigDNA"]
            path_name = row["PathName_OrigDNA"]

            well, site = _parse_well_site_from_filename(dna_filename)

            # Extract plate_dir from PathName_OrigDNA
            plate_dir_match = re.search(r".*/images/([^/]+)/Images", path_name)
            if not plate_dir_match:
                continue
            plate_dir = plate_dir_match.group(1)

            dna_tiff_path = f"{images_base}/{plate_dir}/Images/{dna_filename}"

            all_rows.append({
                "plate": plate,
                "well": well,
                "site": site,
                "dna_tiff_path": dna_tiff_path,
            })

    conn.close()

    df = pl.DataFrame(all_rows)
    logger.info(
        f"  Enumerated {len(df):,} sites across "
        f"{df['plate'].n_unique()} plates for {batch_id}"
    )
    return df


# ── Metric computation ───────────────────────────────────────────────────


def _compute_one_tiff(args: tuple) -> dict | None:
    """Worker: load one TIFF and compute 9 metrics.

    Args: (plate, well, site, channel, tiff_path)
    Returns: dict with plate, well, site, channel, 9 metrics, tiff_path.
    """
    plate, well, site, channel, tiff_path = args
    tifffile = _import_tifffile()
    try:
        img = tifffile.imread(tiff_path)
    except (FileNotFoundError, Exception) as e:
        logger.debug(f"  Cannot read {tiff_path}: {e}")
        return None

    # Empty/blank image check: if max pixel == 0 or image is constant,
    # return NaN metrics so this site gets auto-flagged
    if img.max() == img.min():
        return {
            "plate": plate, "well": well, "site": site,
            "channel": channel, "tiff_path": tiff_path,
            **{k: float("nan") for k in ALL_METRIC_KEYS},
        }

    metrics = compute_image_quality(img)
    return {
        "plate": plate,
        "well": well,
        "site": site,
        "channel": channel,
        "tiff_path": tiff_path,
        **metrics,
    }


def _derive_channel_path(dna_path: str, channel: str) -> str:
    """Derive TIFF path for any channel from the DNA (ch1) path."""
    ch_code = TIFF_CHANNEL_MAP[channel]
    return dna_path.replace("ch1sk1fk1fl1", f"{ch_code}sk1fk1fl1")


def compute_all_site_metrics(
    site_df: pl.DataFrame,
    num_workers: int = 128,
    benchmark: bool = False,
) -> pl.DataFrame:
    """Compute image quality metrics for all site TIFFs.

    Parameters
    ----------
    site_df : pl.DataFrame
        Output of enumerate_site_tiffs() with columns: plate, well, site, dna_tiff_path.
    num_workers : int
        Number of ProcessPoolExecutor workers.
    benchmark : bool
        If True, print benchmark report.

    Returns
    -------
    DataFrame with one row per (plate, well, site, channel), 9 metrics + tiff_path.
    """
    # Build work items: 4 channels per site
    work_items = []
    for row in site_df.iter_rows(named=True):
        for ch in CHANNELS:
            tiff_path = _derive_channel_path(row["dna_tiff_path"], ch)
            work_items.append((row["plate"], row["well"], row["site"], ch, tiff_path))

    total = len(work_items)
    logger.info(f"  Computing metrics for {total:,} TIFFs with {num_workers} workers...")

    results = []
    t0 = time.time()

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = {executor.submit(_compute_one_tiff, item): item for item in work_items}

        with tqdm(total=total, desc="Site QC metrics", unit="tiff") as pbar:
            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    results.append(result)
                pbar.update(1)

    elapsed = time.time() - t0

    # Memory stats
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB → MB on Linux

    logger.info(
        f"  Completed: {len(results):,}/{total:,} TIFFs in {elapsed:.1f}s "
        f"({total/elapsed:.0f} TIFFs/s), peak RSS: {rss_mb:.0f} MB"
    )

    if benchmark:
        _print_benchmark_report(total, elapsed, rss_mb, num_workers, site_df)

    return pl.DataFrame(results)


def _print_benchmark_report(
    total_tiffs: int,
    elapsed: float,
    rss_mb: float,
    num_workers: int,
    site_df: pl.DataFrame,
) -> None:
    """Print benchmark report for single-plate test run."""
    n_sites = len(site_df)
    n_plates = site_df["plate"].n_unique()
    tiff_size_mb = 1080 * 1080 * 2 / 1e6  # uint16
    total_data_gb = total_tiffs * tiff_size_mb / 1024

    print("\n" + "=" * 60)
    print("BENCHMARK REPORT")
    print("=" * 60)
    print(f"Plates:         {n_plates}")
    print(f"Sites:          {n_sites:,}")
    print(f"TIFFs:          {total_tiffs:,} ({total_data_gb:.1f} GB)")
    print(f"Workers:        {num_workers}")
    print(f"Wall time:      {elapsed:.1f}s")
    print(f"Throughput:     {total_tiffs/elapsed:.0f} TIFFs/s")
    print(f"RAID read rate: {total_data_gb/elapsed*1024:.0f} MB/s")
    print(f"Peak RSS:       {rss_mb:.0f} MB")
    print(f"Per-worker est: {rss_mb/num_workers:.0f} MB")
    print()
    print("Extrapolation to full batch (8 plates):")
    full_batch_tiffs = total_tiffs * 8 / n_plates
    full_batch_time = full_batch_tiffs / (total_tiffs / elapsed)
    print(f"  TIFFs:     {full_batch_tiffs:,.0f}")
    print(f"  Est. time: {full_batch_time:.0f}s ({full_batch_time/60:.1f} min)")
    print(f"  Est. RSS:  {rss_mb:.0f} MB (same — workers reuse memory)")
    print("=" * 60 + "\n")


# ── Outlier detection (RobustMAD) ────────────────────────────────────────


def flag_outlier_sites(
    site_metrics: pl.DataFrame,
    num_mad: float = SITE_QC_NUM_MAD,
    min_flagged_metrics: int = SITE_QC_MIN_FLAGGED_METRICS,
) -> pl.DataFrame:
    """Flag outlier sites using per-plate per-channel RobustMAD.

    For each (plate, channel, metric): flag if value deviates > num_mad * MAD
    from the plate-channel median.

    A channel is flagged if >= min_flagged_metrics metrics are outliers.
    A site is flagged if ANY channel is flagged.

    Returns
    -------
    DataFrame with one row per (plate, well, site):
        flag_DNA, flag_GFP, flag_AGP, flag_Mito, flag_any_channel,
        n_flagged_metrics_DNA, ..., n_flagged_metrics_Mito
    """
    # Compute per-plate per-channel thresholds
    threshold_records = []

    for (plate, channel), group in site_metrics.group_by(["plate", "channel"]):
        for metric in ALL_METRIC_KEYS:
            vals = group[metric].drop_nulls().to_numpy()
            vals = vals[np.isfinite(vals)]  # exclude NaN/Inf from threshold calc
            if len(vals) < 10:
                continue
            median_val = float(np.median(vals))
            mad_val = float(np.median(np.abs(vals - median_val)))

            # MAD = 0 means all values identical — skip this metric
            if mad_val < 1e-12:
                continue

            threshold_records.append({
                "plate": plate,
                "channel": channel,
                "metric": metric,
                "median": median_val,
                "mad": mad_val,
                "low_thresh": median_val - num_mad * mad_val,
                "high_thresh": median_val + num_mad * mad_val,
            })

    thresholds = pl.DataFrame(threshold_records)

    # Apply thresholds: for each site-channel, count how many metrics are outliers
    flag_rows = []

    for (plate, well, site), site_group in site_metrics.group_by(["plate", "well", "site"]):
        row = {"plate": plate, "well": well, "site": site}

        any_channel_flagged = False

        for ch in CHANNELS:
            ch_data = site_group.filter(pl.col("channel") == ch)
            if ch_data.height == 0:
                row[f"flag_{ch}"] = True  # missing channel = flagged
                row[f"n_flagged_metrics_{ch}"] = 9
                any_channel_flagged = True
                continue

            ch_row = ch_data.row(0, named=True)

            # NaN metrics = empty/unreadable image → auto-flag
            _all_nan = all(
                ch_row.get(m) is None or (isinstance(ch_row.get(m), float) and np.isnan(ch_row.get(m)))
                for m in ALL_METRIC_KEYS
            )
            if _all_nan:
                row[f"flag_{ch}"] = True
                row[f"n_flagged_metrics_{ch}"] = 9
                any_channel_flagged = True
                continue

            ch_thresholds = thresholds.filter(
                (pl.col("plate") == plate) & (pl.col("channel") == ch)
            )

            n_outliers = 0
            for t_row in ch_thresholds.iter_rows(named=True):
                metric = t_row["metric"]
                val = ch_row.get(metric)
                if val is None or (isinstance(val, float) and np.isnan(val)):
                    n_outliers += 1  # NaN metric counts as outlier
                    continue

                if metric in SITE_QC_LOW_IS_BAD:
                    if val < t_row["low_thresh"]:
                        n_outliers += 1
                elif metric in SITE_QC_HIGH_IS_BAD:
                    if val > t_row["high_thresh"]:
                        n_outliers += 1

            ch_flagged = n_outliers >= min_flagged_metrics
            row[f"flag_{ch}"] = ch_flagged
            row[f"n_flagged_metrics_{ch}"] = n_outliers
            if ch_flagged:
                any_channel_flagged = True

        row["flag_any_channel"] = any_channel_flagged
        flag_rows.append(row)

    return pl.DataFrame(flag_rows)


# ── Well-level verdicts ──────────────────────────────────────────────────


def compute_well_verdicts(
    site_qc_flags: pl.DataFrame,
    well_drop_threshold: int = SITE_QC_WELL_DROP_THRESHOLD,
) -> pl.DataFrame:
    """Compute well-level drop verdicts.

    If >= well_drop_threshold sites are flagged -> drop entire well.
    Otherwise, only drop the flagged sites.
    """
    rows = []

    for (plate, well), group in site_qc_flags.group_by(["plate", "well"]):
        n_total = group.height
        flagged = group.filter(pl.col("flag_any_channel"))
        n_flagged = flagged.height
        drop_well = n_flagged >= well_drop_threshold

        if drop_well:
            drop_sites = sorted(group["site"].to_list())
        else:
            drop_sites = sorted(flagged["site"].to_list()) if n_flagged > 0 else []

        rows.append({
            "plate": plate,
            "well": well,
            "n_sites_total": n_total,
            "n_sites_flagged": n_flagged,
            "drop_well": drop_well,
            "drop_sites": drop_sites,
        })

    return pl.DataFrame(rows)


# ── Summary ──────────────────────────────────────────────────────────────


def write_qc_summary(
    site_metrics: pl.DataFrame,
    site_qc_flags: pl.DataFrame,
    well_qc_flags: pl.DataFrame,
    out_dir: Path,
    batch_id: str,
    num_mad: float,
    min_flagged_metrics: int,
) -> None:
    """Write JSON summary of QC results."""
    total_sites = site_qc_flags.height
    flagged_sites = site_qc_flags.filter(pl.col("flag_any_channel")).height
    total_wells = well_qc_flags.height
    dropped_wells = well_qc_flags.filter(pl.col("drop_well")).height
    partially_dropped = well_qc_flags.filter(
        (~pl.col("drop_well")) & (pl.col("n_sites_flagged") > 0)
    ).height

    # Per-plate breakdown
    per_plate = {}
    for plate in sorted(site_qc_flags["plate"].unique().to_list()):
        plate_flags = site_qc_flags.filter(pl.col("plate") == plate)
        plate_wells = well_qc_flags.filter(pl.col("plate") == plate)
        per_plate[plate] = {
            "total_sites": plate_flags.height,
            "flagged_sites": plate_flags.filter(pl.col("flag_any_channel")).height,
            "total_wells": plate_wells.height,
            "dropped_wells": plate_wells.filter(pl.col("drop_well")).height,
            "partially_dropped_wells": plate_wells.filter(
                (~pl.col("drop_well")) & (pl.col("n_sites_flagged") > 0)
            ).height,
        }

    # Per-channel flag rates
    per_channel = {}
    for ch in CHANNELS:
        ch_flagged = site_qc_flags.filter(pl.col(f"flag_{ch}")).height
        per_channel[ch] = {
            "flagged_sites": ch_flagged,
            "flag_rate": round(ch_flagged / max(total_sites, 1) * 100, 2),
        }

    summary = {
        "batch": batch_id,
        "parameters": {
            "num_mad": num_mad,
            "min_flagged_metrics": min_flagged_metrics,
            "well_drop_threshold": SITE_QC_WELL_DROP_THRESHOLD,
        },
        "totals": {
            "total_sites": total_sites,
            "flagged_sites": flagged_sites,
            "flag_rate_pct": round(flagged_sites / max(total_sites, 1) * 100, 2),
            "total_wells": total_wells,
            "dropped_wells": dropped_wells,
            "partially_dropped_wells": partially_dropped,
        },
        "per_plate": per_plate,
        "per_channel": per_channel,
    }

    out_path = out_dir / "qc_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    logger.info(f"  Summary: {out_path}")


# ── Main entry point ─────────────────────────────────────────────────────


def run_site_qc(
    batch_id: str,
    num_workers: int = 128,
    num_mad: float = SITE_QC_NUM_MAD,
    min_flagged_metrics: int = SITE_QC_MIN_FLAGGED_METRICS,
    plate_filter: str | None = None,
    benchmark: bool = False,
) -> Path:
    """Run site-level TIFF QC for a batch.

    Returns output directory path.
    """
    t0 = time.time()
    _import_tifffile()
    logger.info(f"{'='*60}")
    logger.info(f"Site QC: {batch_id}" + (f" (plate={plate_filter})" if plate_filter else ""))
    logger.info(f"  Parameters: num_mad={num_mad}, min_flagged={min_flagged_metrics}")

    # 1. Enumerate sites from SQLite
    site_df = enumerate_site_tiffs(batch_id, plate_filter=plate_filter)

    # 2. Compute metrics (parallel)
    site_metrics = compute_all_site_metrics(
        site_df, num_workers=num_workers, benchmark=benchmark,
    )

    if site_metrics.height == 0:
        logger.error(f"  No metrics computed for {batch_id}")
        return SITE_QC_DIR / batch_id

    # 2b. Backfill missing sites — sites enumerated but with no metrics
    #     (TIFF missing, unreadable, or empty). These must be auto-flagged.
    _expected = site_df.select("plate", "well", "site")
    _got = site_metrics.select("plate", "well", "site").unique()
    _missing = _expected.join(_got, on=["plate", "well", "site"], how="anti")
    if _missing.height > 0:
        n_missing_sites = _missing.height
        logger.warning(
            f"  {n_missing_sites} sites missing metrics (TIFF unreadable/empty) — auto-flagging"
        )
        # Create NaN metric rows for missing site-channel combinations
        _nan_rows = []
        for _row in _missing.iter_rows(named=True):
            for _ch in CHANNELS:
                _tiff_path = _derive_channel_path(
                    site_df.filter(
                        (pl.col("plate") == _row["plate"])
                        & (pl.col("well") == _row["well"])
                        & (pl.col("site") == _row["site"])
                    )["dna_tiff_path"][0],
                    _ch,
                )
                _nan_rows.append({
                    "plate": _row["plate"],
                    "well": _row["well"],
                    "site": _row["site"],
                    "channel": _ch,
                    "tiff_path": _tiff_path,
                    **{k: float("nan") for k in ALL_METRIC_KEYS},
                })
        site_metrics = pl.concat([site_metrics, pl.DataFrame(_nan_rows)])

    # 3. Flag outliers
    logger.info("  Flagging outlier sites (RobustMAD)...")
    site_qc_flags = flag_outlier_sites(site_metrics, num_mad=num_mad, min_flagged_metrics=min_flagged_metrics)
    flagged_count = site_qc_flags.filter(pl.col("flag_any_channel")).height
    logger.info(
        f"  Flagged: {flagged_count:,}/{site_qc_flags.height:,} sites "
        f"({flagged_count/max(site_qc_flags.height,1)*100:.1f}%)"
    )

    # 4. Well verdicts
    logger.info("  Computing well verdicts...")
    well_qc_flags = compute_well_verdicts(site_qc_flags)
    dropped_wells = well_qc_flags.filter(pl.col("drop_well")).height
    logger.info(
        f"  Dropped wells: {dropped_wells:,}/{well_qc_flags.height:,} "
        f"({dropped_wells/max(well_qc_flags.height,1)*100:.1f}%)"
    )

    # 5. Save outputs (plate-filtered runs stay isolated under plates/<plate>)
    out_dir = resolve_site_qc_output_dir(batch_id, plate_filter)
    out_dir.mkdir(parents=True, exist_ok=True)

    site_metrics.write_parquet(out_dir / "site_metrics.parquet")
    site_qc_flags.write_parquet(out_dir / "site_qc_flags.parquet")
    well_qc_flags.write_parquet(out_dir / "well_qc_flags.parquet")
    logger.info(f"  Saved to {out_dir}")

    # 6. Summary
    write_qc_summary(
        site_metrics, site_qc_flags, well_qc_flags, out_dir,
        batch_id, num_mad, min_flagged_metrics,
    )

    elapsed = time.time() - t0
    logger.info(f"  Total: {elapsed:.1f}s ({elapsed/60:.1f} min)")

    return out_dir


# ── CLI ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Site-level TIFF image QC")
    parser.add_argument(
        "--batch", type=str, default=None,
        help="Batch ID (e.g. 2025_01_27_Batch_13). Default: all focus batches.",
    )
    parser.add_argument(
        "--plate", type=str, default=None,
        help="Filter to single plate (e.g. 2025_01_27_B13A7A8P1_T1).",
    )
    parser.add_argument("--workers", type=int, default=128, help="Number of CPU workers (default: 128)")
    parser.add_argument("--num-mad", type=float, default=SITE_QC_NUM_MAD, help=f"MAD multiplier (default: {SITE_QC_NUM_MAD})")
    parser.add_argument("--min-flagged", type=int, default=SITE_QC_MIN_FLAGGED_METRICS, help=f"Min outlier metrics per channel (default: {SITE_QC_MIN_FLAGGED_METRICS})")
    parser.add_argument("--benchmark", action="store_true", help="Print benchmark report (I/O, compute, memory)")
    args = parser.parse_args()

    batches = [args.batch] if args.batch else FOCUS_BATCHES

    output_dirs = []
    for batch in batches:
        out = run_site_qc(
            batch_id=batch,
            num_workers=args.workers,
            num_mad=args.num_mad,
            min_flagged_metrics=args.min_flagged,
            plate_filter=args.plate,
            benchmark=args.benchmark,
        )
        output_dirs.append(out)

    if output_dirs:
        from prot_loc_benchmark.provenance import record
        record(output_dirs=output_dirs)
