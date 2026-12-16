#!/usr/bin/env python3
"""
Generate crop manifest from CellProfiler profiles for GPU crop extraction.

Reads profiles.parquet → applies cell-level QC → resolves TIFF paths → saves manifest.

Cell-level QC filters (applied sequentially):
  1. Area ratio: 0.08 ≤ Nuclei_Area / Cells_Area ≤ 0.40
  2. Boundary: 64 ≤ Center_X/Y ≤ 1016 (ensures 128x128 crop fits in 1080x1080 image)
  3. GFP MAD: Exclude cells with GFP MeanIntensity > ±5 MAD from per-well median
  4. Min cells per allele: Drop alleles with < 100 cells after above filters

TIFF path resolution:
  Queries SQLite Image table for filenames, rewrites AWS paths to local paths.

Output:
  data/interim/crop_manifest/{batch}/manifest.parquet

Usage:
    pixi run python pipeline/04_select_cells.py
    pixi run python pipeline/04_select_cells.py --batch 2025_01_27_Batch_13
    pixi run python pipeline/04_select_cells.py --verify-paths
"""

import argparse
import time
from pathlib import Path

import duckdb
import polars as pl
from loguru import logger

from prot_loc_benchmark.config import (
    CELLPROFILER_DIR,
    CROP_HALF,
    CROP_MANIFEST_DIR,
    FOCUS_BATCHES,
    QC_MAX_AREA_RATIO,
    QC_MAX_CENTER,
    QC_MIN_AREA_RATIO,
    QC_MIN_CELLS_PER_ALLELE,
    QC_MIN_CENTER,
    QC_NUM_MAD,
    SITE_QC_DIR,
    get_sqlite_dir,
    resolve_images_base,
)

# GFP intensity column used for per-well MAD outlier filtering
CELL_GFP_QC_COL = "Cells_Intensity_MeanIntensity_GFP"

# Columns needed from profiles.parquet
METADATA_COLS = [
    "Metadata_Plate",
    "Metadata_Well",
    "Metadata_Site",
    "Metadata_TableNumber",
    "Metadata_ImageNumber",
    "Metadata_ObjectNumber",
    "Metadata_gene_allele",
    "Metadata_symbol",
    "Metadata_node_type",
]

QC_COLS = [
    "Nuclei_AreaShape_Center_X",
    "Nuclei_AreaShape_Center_Y",
    "Cells_AreaShape_Area",
    "Nuclei_AreaShape_Area",
    CELL_GFP_QC_COL,
]

def get_profiles_path(batch_id: str) -> Path:
    """Resolve profiles.parquet for a batch."""
    path = CELLPROFILER_DIR / batch_id / "profiles.parquet"
    if path.exists():
        return path
    raise FileNotFoundError(
        f"Profiles not found: {path}. "
        f"Generate per-batch profiles from SQLite with analyses/channel_ablations/generate_cp_profiles_sqlite.py "
        f"or set MISLOCUS_RAW_PROFILES."
    )


def load_profiles(batch_id: str) -> pl.LazyFrame:
    """Load profiles with only needed columns."""
    path = get_profiles_path(batch_id)
    all_cols = METADATA_COLS + QC_COLS
    logger.info(f"Loading profiles from {path}")
    return pl.scan_parquet(path).select(all_cols)


def apply_qc_filters_plated_only(df: pl.LazyFrame) -> pl.DataFrame:
    """Materialize and filter to plated wells only (non-null gene_allele).

    This runs BEFORE site-level image QC so that site QC only sees
    plated wells with real allele assignments.
    """
    profiles = df.collect()
    logger.info(f"  Initial cells: {len(profiles):,}")

    profiles = profiles.filter(pl.col("Metadata_gene_allele").is_not_null())
    logger.info(f"  After plated-well filter: {len(profiles):,}")

    return profiles


def apply_cell_qc_filters(profiles: pl.DataFrame) -> pl.DataFrame:
    """Apply cell-level morphological QC filters.

    Runs AFTER site-level image QC so that per-well statistics (GFP MAD)
    are computed only on cells from good-quality sites.

    Filters applied sequentially:
      1. Area ratio: 0.08 <= Nuc/Cell area <= 0.40
      2. Boundary: crop center within [64, 1016]
      3. GFP MAD: ±5 MAD from per-well median (computed on good-image cells only)
      4. Min cells per allele: >= 100 cells
    """
    logger.info(f"  Cells entering cell QC: {len(profiles):,}")

    # Filter 1: Area ratio
    profiles = profiles.with_columns(
        (pl.col("Nuclei_AreaShape_Area") / pl.col("Cells_AreaShape_Area")).alias("_area_ratio")
    ).filter(
        (pl.col("_area_ratio") >= QC_MIN_AREA_RATIO)
        & (pl.col("_area_ratio") <= QC_MAX_AREA_RATIO)
    ).drop("_area_ratio")
    logger.info(f"  After area ratio [{QC_MIN_AREA_RATIO}, {QC_MAX_AREA_RATIO}]: {len(profiles):,}")

    # Filter 2: Boundary (crop must fit within 1080x1080)
    profiles = profiles.filter(
        (pl.col("Nuclei_AreaShape_Center_X") >= QC_MIN_CENTER)
        & (pl.col("Nuclei_AreaShape_Center_X") <= QC_MAX_CENTER)
        & (pl.col("Nuclei_AreaShape_Center_Y") >= QC_MIN_CENTER)
        & (pl.col("Nuclei_AreaShape_Center_Y") <= QC_MAX_CENTER)
    )
    logger.info(f"  After boundary [{QC_MIN_CENTER}, {QC_MAX_CENTER}]: {len(profiles):,}")

    # Filter 3: GFP intensity outliers (per-well, ±NUM_MAD using CELL_GFP_QC_COL)
    # Now computed ONLY on cells from good-quality sites
    well_stats = profiles.group_by(["Metadata_Plate", "Metadata_Well"]).agg(
        pl.col(CELL_GFP_QC_COL).median().alias("_well_median")
    )
    profiles = profiles.join(well_stats, on=["Metadata_Plate", "Metadata_Well"])

    # Compute MAD per well
    profiles = profiles.with_columns(
        (pl.col(CELL_GFP_QC_COL) - pl.col("_well_median")).abs().alias("_abs_dev")
    )
    mad_stats = profiles.group_by(["Metadata_Plate", "Metadata_Well"]).agg(
        pl.col("_abs_dev").median().alias("_well_mad")
    )
    profiles = profiles.join(mad_stats, on=["Metadata_Plate", "Metadata_Well"])

    profiles = profiles.filter(
        (pl.col(CELL_GFP_QC_COL) >= pl.col("_well_median") - QC_NUM_MAD * pl.col("_well_mad"))
        & (pl.col(CELL_GFP_QC_COL) <= pl.col("_well_median") + QC_NUM_MAD * pl.col("_well_mad"))
    ).drop("_well_median", "_abs_dev", "_well_mad")
    logger.info(f"  After GFP MAD filter (+-{QC_NUM_MAD} MAD on {CELL_GFP_QC_COL}): {len(profiles):,}")

    # Filter 4: Minimum cells per allele
    allele_counts = profiles.group_by("Metadata_gene_allele").len()
    keep_alleles = (
        allele_counts.filter(pl.col("len") >= QC_MIN_CELLS_PER_ALLELE)
        .select("Metadata_gene_allele")
        .to_series()
        .to_list()
    )
    profiles = profiles.filter(pl.col("Metadata_gene_allele").is_in(keep_alleles))
    logger.info(
        f"  After min cells (>={QC_MIN_CELLS_PER_ALLELE}, {len(keep_alleles)} alleles): {len(profiles):,}"
    )

    return profiles


def apply_qc_filters(df: pl.LazyFrame) -> pl.DataFrame:
    """Apply all QC filters (backward-compatible wrapper).

    Combines plated-well filter + cell-level QC. Does NOT include site QC.
    """
    profiles = apply_qc_filters_plated_only(df)
    return apply_cell_qc_filters(profiles)


def resolve_tiff_paths(profiles: pl.DataFrame, batch_id: str) -> pl.DataFrame:
    """Join with SQLite Image table to get TIFF filenames, then build local paths.

    The Image table in SQLite has source paths like:
      ${MISLOCUS_RAW_IMAGES:-data/raw/cpg0020-varchamp}/broad/images/{batch}/images/{plate_dir}/Images

    We extract {plate_dir} and reconstruct local paths.
    """
    sqlite_dir = get_sqlite_dir(batch_id)
    images_base = resolve_images_base(batch_id)

    plates = profiles.select("Metadata_Plate").unique().to_series().to_list()
    logger.info(f"  Resolving TIFF paths for {len(plates)} plates...")

    all_image_dfs = []

    conn = duckdb.connect(":memory:")
    conn.execute("INSTALL sqlite_scanner; LOAD sqlite_scanner")

    for plate in plates:
        sqlite_path = sqlite_dir / plate / f"{plate}.sqlite"
        if not sqlite_path.exists():
            logger.warning(f"  SQLite not found: {sqlite_path}, skipping plate")
            continue

        image_df = conn.execute(f"""
            SELECT
                TableNumber,
                ImageNumber,
                FileName_OrigDNA,
                FileName_OrigGFP,
                PathName_OrigDNA
            FROM sqlite_scan('{sqlite_path}', 'Image')
        """).pl()

        image_df = image_df.with_columns(pl.lit(plate).alias("_plate"))
        all_image_dfs.append(image_df)

    conn.close()

    if not all_image_dfs:
        raise ValueError(f"No Image tables found for {batch_id}")

    image_meta = pl.concat(all_image_dfs)

    # Join on (Plate, TableNumber, ImageNumber)
    profiles = profiles.join(
        image_meta,
        left_on=["Metadata_Plate", "Metadata_TableNumber", "Metadata_ImageNumber"],
        right_on=["_plate", "TableNumber", "ImageNumber"],
        how="left",
    )

    # Extract plate directory from PathName_OrigDNA
    # Path format: ${MISLOCUS_RAW_IMAGES:-data/raw/cpg0020-varchamp}/.../images/{plate_dir}/Images
    profiles = profiles.with_columns(
        pl.col("PathName_OrigDNA")
        .str.extract(r".*/images/([^/]+)/Images", 1)
        .alias("_plate_dir")
    )

    # Build local TIFF paths
    profiles = profiles.with_columns([
        pl.concat_str(
            [pl.lit(images_base), pl.col("_plate_dir"), pl.lit("Images"), pl.col("FileName_OrigDNA")],
            separator="/",
        ).alias("DNA_tiffpath"),
        pl.concat_str(
            [pl.lit(images_base), pl.col("_plate_dir"), pl.lit("Images"), pl.col("FileName_OrigGFP")],
            separator="/",
        ).alias("GFP_tiffpath"),
    ])

    # Derive AGP (ch3) and Mito (ch4) from DNA filename
    profiles = profiles.with_columns([
        pl.col("DNA_tiffpath").str.replace("ch1sk1fk1fl1", "ch3sk1fk1fl1").alias("AGP_tiffpath"),
        pl.col("DNA_tiffpath").str.replace("ch1sk1fk1fl1", "ch4sk1fk1fl1").alias("Mito_tiffpath"),
    ])

    # Drop intermediate columns
    profiles = profiles.drop(
        "FileName_OrigDNA", "FileName_OrigGFP", "PathName_OrigDNA", "_plate_dir"
    )

    return profiles


def add_crop_coords_and_ids(profiles: pl.DataFrame) -> pl.DataFrame:
    """Add crop coordinates and cell/site identifiers."""
    return profiles.with_columns([
        # Crop coordinates
        (pl.col("Nuclei_AreaShape_Center_X") - CROP_HALF).round().cast(pl.Int32).alias("x_low"),
        (pl.col("Nuclei_AreaShape_Center_X") + CROP_HALF).round().cast(pl.Int32).alias("x_high"),
        (pl.col("Nuclei_AreaShape_Center_Y") - CROP_HALF).round().cast(pl.Int32).alias("y_low"),
        (pl.col("Nuclei_AreaShape_Center_Y") + CROP_HALF).round().cast(pl.Int32).alias("y_high"),
        # Identifiers
        pl.concat_str(
            ["Metadata_Plate", "Metadata_Well", "Metadata_ImageNumber", "Metadata_ObjectNumber"],
            separator="_",
        ).alias("Metadata_CellID"),
        pl.concat_str(
            ["Metadata_Plate", "Metadata_Well", "Metadata_Site"],
            separator="_",
        ).alias("Metadata_SiteID"),
    ])


# Final output columns
OUTPUT_COLUMNS = [
    "Metadata_CellID",
    "Metadata_SiteID",
    "Metadata_Plate",
    "Metadata_Well",
    "Metadata_Site",
    "Metadata_ImageNumber",
    "Metadata_ObjectNumber",
    "Metadata_gene_allele",
    "Metadata_symbol",
    "Metadata_node_type",
    "Nuclei_AreaShape_Center_X",
    "Nuclei_AreaShape_Center_Y",
    "x_low",
    "x_high",
    "y_low",
    "y_high",
    "DNA_tiffpath",
    "GFP_tiffpath",
    "AGP_tiffpath",
    "Mito_tiffpath",
]


def apply_site_qc_filter(
    profiles: pl.DataFrame,
    batch_id: str,
    allow_missing_site_qc: bool = False,
) -> pl.DataFrame:
    """Drop cells from QC-failed sites and wells.

    Reads well_qc_flags.parquet and verifies site_qc_flags.parquet produced by
    pipeline/03_site_image_qc.py. Fails closed unless ``allow_missing_site_qc`` is True.

    Logic:
      1. Drop ALL cells in wells where drop_well=True (>= threshold flagged sites)
      2. Drop cells in specific flagged sites (for non-dropped wells)

    Min cells per allele is NOT rechecked here — apply_cell_qc_filters()
    runs after this function and handles it naturally.
    """
    qc_dir = SITE_QC_DIR / batch_id
    well_qc_path = qc_dir / "well_qc_flags.parquet"
    site_qc_path = qc_dir / "site_qc_flags.parquet"

    if not well_qc_path.exists() or not site_qc_path.exists():
        msg = (
            f"Missing site QC outputs under {qc_dir} "
            f"(required: well_qc_flags.parquet and site_qc_flags.parquet). "
            f"Run: pixi run python pipeline/03_site_image_qc.py --batch {batch_id}"
        )
        if not allow_missing_site_qc:
            raise FileNotFoundError(f"{msg} (or pass --allow-missing-site-qc to bypass).")
        logger.warning(f"  {msg} — bypassing site-level filter (--allow-missing-site-qc)")
        return profiles

    well_flags = pl.read_parquet(well_qc_path)
    n_before = len(profiles)

    # Step 1: Drop entire wells where drop_well=True
    drop_wells = well_flags.filter(pl.col("drop_well")).select(
        pl.col("plate").alias("Metadata_Plate"),
        pl.col("well").alias("Metadata_Well"),
    )
    if drop_wells.height > 0:
        profiles = profiles.join(drop_wells, on=["Metadata_Plate", "Metadata_Well"], how="anti")
        n_after_well_drop = len(profiles)
        logger.info(
            f"  Site QC well drop: {n_before - n_after_well_drop:,} cells removed "
            f"({drop_wells.height} wells dropped)"
        )
    else:
        n_after_well_drop = n_before
        logger.info("  Site QC well drop: 0 wells dropped")

    # Step 2: Drop flagged sites in non-dropped wells (vectorized via explode)
    non_dropped_with_flags = well_flags.filter(
        (~pl.col("drop_well")) & (pl.col("n_sites_flagged") > 0)
    )

    if non_dropped_with_flags.height > 0:
        drop_sites_df = (
            non_dropped_with_flags
            .select(
                pl.col("plate").alias("Metadata_Plate"),
                pl.col("well").alias("Metadata_Well"),
                pl.col("drop_sites"),
            )
            .explode("drop_sites")
            .rename({"drop_sites": "Metadata_Site"})
            .cast({"Metadata_Site": pl.Int64})
        )
        if drop_sites_df.height > 0:
            profiles = profiles.join(
                drop_sites_df,
                on=["Metadata_Plate", "Metadata_Well", "Metadata_Site"],
                how="anti",
            )
            logger.info(
                f"  Site QC site drop: {n_after_well_drop - len(profiles):,} cells removed "
                f"({drop_sites_df.height} sites from {non_dropped_with_flags.height} wells)"
            )
    else:
        logger.info("  Site QC site drop: 0 individual sites dropped")

    logger.info(
        f"  Site QC total: {n_before:,} → {len(profiles):,} cells "
        f"({n_before - len(profiles):,} removed, {(n_before - len(profiles))/max(n_before,1)*100:.1f}%)"
    )

    return profiles


def generate_manifest(
    batch_id: str,
    verify_paths: bool = False,
    allow_missing_site_qc: bool = False,
) -> Path:
    """Generate crop manifest for a batch.

    Parameters
    ----------
    batch_id : str
        Batch identifier
    verify_paths : bool
        If True, check that a sample of TIFF paths exist on disk

    Returns
    -------
    Path
        Path to saved manifest
    """
    logger.info(f"{'='*70}")
    logger.info(f"GENERATING CROP MANIFEST: {batch_id}")
    logger.info(f"{'='*70}")
    t_start = time.time()

    # Step 1: Load profiles
    profiles_lf = load_profiles(batch_id)

    # Step 2: Apply site-level image QC (drop bad wells/sites FIRST)
    # Image quality is the most fundamental filter — if the acquisition
    # is bad, cell-level metrics (area ratio, GFP intensity) are unreliable.
    # Removing bad sites first also ensures per-well GFP MAD statistics
    # are not distorted by blank/corrupted sites.
    logger.info("Applying site-level image QC filter...")
    profiles = apply_qc_filters_plated_only(profiles_lf)
    profiles = apply_site_qc_filter(profiles, batch_id, allow_missing_site_qc=allow_missing_site_qc)

    # Step 3: Apply cell-level QC filters (on good-image cells only)
    logger.info("Applying cell-level QC filters...")
    profiles = apply_cell_qc_filters(profiles)

    # Step 4: Resolve TIFF paths from SQLite Image table
    logger.info("Resolving TIFF paths...")
    profiles = resolve_tiff_paths(profiles, batch_id)

    # Step 5: Add crop coordinates and identifiers
    profiles = add_crop_coords_and_ids(profiles)

    # Select final columns
    manifest = profiles.select([c for c in OUTPUT_COLUMNS if c in profiles.columns])

    # Step 6: Verify paths if requested
    if verify_paths:
        logger.info("Verifying sample TIFF paths...")
        sample = manifest.sample(min(10, len(manifest)), seed=42)
        n_ok, n_missing = 0, 0
        for row in sample.iter_rows(named=True):
            for col in ["DNA_tiffpath", "GFP_tiffpath", "AGP_tiffpath", "Mito_tiffpath"]:
                p = Path(row[col])
                if p.exists():
                    n_ok += 1
                else:
                    n_missing += 1
                    logger.warning(f"  Missing: {p}")
        logger.info(f"  Path check: {n_ok} OK, {n_missing} missing (out of {n_ok + n_missing})")

    # Save
    output_path = CROP_MANIFEST_DIR / batch_id / "manifest.parquet"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_parquet(output_path)

    # Report
    n_cells = len(manifest)
    n_alleles = manifest.select("Metadata_gene_allele").n_unique()
    n_sites = manifest.select("Metadata_SiteID").n_unique()
    n_plates = manifest.select("Metadata_Plate").n_unique()
    elapsed = time.time() - t_start

    logger.info(f"{'='*70}")
    logger.info(f"MANIFEST COMPLETE: {batch_id}")
    logger.info(f"  Cells: {n_cells:,}")
    logger.info(f"  Alleles: {n_alleles}")
    logger.info(f"  Sites: {n_sites:,}")
    logger.info(f"  Plates: {n_plates}")
    logger.info(f"  Output: {output_path}")
    logger.info(f"  Time: {elapsed:.1f}s")
    logger.info(f"{'='*70}")

    # Print top alleles
    allele_counts = manifest.group_by("Metadata_gene_allele").len().sort("len", descending=True)
    for row in allele_counts.head(10).iter_rows(named=True):
        logger.info(f"    {row['Metadata_gene_allele']}: {row['len']:,} cells")
    if len(allele_counts) > 10:
        logger.info(f"    ... and {len(allele_counts) - 10} more")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Generate crop manifest from CellProfiler profiles"
    )
    parser.add_argument(
        "--batch", type=str, help="Batch ID. Defaults to focus batches."
    )
    parser.add_argument(
        "--batches", type=str, help="Comma-separated batch IDs"
    )
    parser.add_argument(
        "--verify-paths", action="store_true",
        help="Verify a sample of TIFF paths exist on disk"
    )
    parser.add_argument(
        "--allow-missing-site-qc", action="store_true",
        help="Allow running without site QC outputs (not recommended; default fails closed)"
    )
    args = parser.parse_args()

    if args.batch:
        batches = [args.batch]
    elif args.batches:
        batches = [b.strip() for b in args.batches.split(",")]
    else:
        batches = FOCUS_BATCHES

    output_dirs = []
    for batch_id in batches:
        out_path = generate_manifest(
            batch_id,
            verify_paths=args.verify_paths,
            allow_missing_site_qc=args.allow_missing_site_qc,
        )
        output_dirs.append(out_path.parent)

    if output_dirs:
        from prot_loc_benchmark.provenance import record
        record(output_dirs=output_dirs)


if __name__ == "__main__":
    main()
