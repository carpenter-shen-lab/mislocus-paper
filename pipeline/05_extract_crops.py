#!/usr/bin/env python3
"""
GPU-accelerated single-cell crop extraction from raw TIFFs.

Reads crop manifest → parallel TIFF I/O → GPU crop → async NPY write.
Crops are stored as raw uint16 — no intensity normalization is applied.
Each downstream model (Cytoself, SubCell, etc.) handles its own normalization.

Architecture (Producer-Consumer-Writer):
  Producer (32 I/O threads): Parallel tifffile.imread for 4 channels per site
  Consumer (main thread):    GPU crop per site batch
  Writer (8 write threads):  Accumulate per-allele, async NPY write on finish

Output per allele (data/interim/single_cell_crops/{batch}/{gene_allele}/):
  dna.npy:           (N, 128, 128) uint16  — raw TIFF pixel values
  gfp.npy:           (N, 128, 128) uint16
  agp.npy:           (N, 128, 128) uint16
  mito.npy:          (N, 128, 128) uint16
  metadata.parquet:  CellID, Plate, Well, Site, ImageNumber, ObjectNumber, Center_X/Y

Usage:
    pixi run -e gpu python pipeline/05_extract_crops.py
    pixi run -e gpu python pipeline/05_extract_crops.py --batch 2025_01_27_Batch_13
    pixi run -e gpu python pipeline/05_extract_crops.py --batch 2025_01_27_Batch_13 --limit-sites 50
    pixi run -e gpu python pipeline/05_extract_crops.py --gpu-id 0 --num-gpus 4
"""

import argparse
import hashlib
import json
import os
import queue
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger
from tqdm import tqdm

from prot_loc_benchmark.config import (
    CROP_HALF,
    CROP_MANIFEST_DIR,
    FOCUS_BATCHES,
    SINGLE_CELL_CROPS_DIR,
)
from prot_loc_benchmark.preprocessing.crop import crop_cells_gpu, get_gpu_memory_info


def _import_tifffile():
    try:
        import tifffile
    except ImportError as exc:
        raise ImportError(
            "tifffile is required for crop extraction; install the 'raw-qc' optional extra "
            "(e.g. `pip install -e '.[raw-qc]'`)."
        ) from exc
    return tifffile


def _import_cupy():
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "cupy is required for GPU crop extraction; install the 'raw-qc' optional extra "
            "(e.g. `pip install -e '.[raw-qc]'`)."
        ) from exc
    return cp

CHANNELS = ["dna", "gfp", "agp", "mito"]
TIFF_COLS = ["DNA_tiffpath", "GFP_tiffpath", "AGP_tiffpath", "Mito_tiffpath"]


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class PipelineConfig:
    """Pipeline configuration."""

    sites_per_batch: int = 256
    queue_size: int = 50
    num_io_threads: int = 32
    num_write_threads: int = 8
    crop_half: int = CROP_HALF


# =============================================================================
# Data Classes
# =============================================================================


@dataclass
class SiteBatch:
    """Batch of sites ready for GPU processing."""

    site_ids: list[str]
    images: dict[str, np.ndarray]  # channel -> (N, H, W) uint16
    cell_metadata: pl.DataFrame
    site_to_batch_idx: dict[str, int]


@dataclass
class ProcessedBatch:
    """Results from GPU processing."""

    crops: dict[str, np.ndarray]  # channel -> (M, 128, 128) uint16
    cell_metadata: pl.DataFrame


# =============================================================================
# I/O Functions
# =============================================================================


def _load_site_worker(args):
    """Worker: load 4-channel TIFFs for one site. Returns (site_id, images_dict, site_df) or None."""
    site_id, site_df = args
    tifffile = _import_tifffile()
    try:
        images = {}
        for ch, col in zip(CHANNELS, TIFF_COLS):
            path = site_df[col][0]
            images[ch] = tifffile.imread(path)
        return (site_id, images, site_df)
    except Exception as e:
        logger.debug(f"Failed to load site {site_id}: {e}")
        return None


def producer_thread(
    site_groups: dict[str, pl.DataFrame],
    input_queue: queue.Queue,
    stop_event: threading.Event,
    config: PipelineConfig,
    pbar: tqdm,
):
    """Producer: parallel TIFF I/O, batches sites, puts SiteBatch objects on queue."""
    site_ids = list(site_groups.keys())
    n_sites = len(site_ids)

    with ThreadPoolExecutor(max_workers=config.num_io_threads) as executor:
        for batch_start in range(0, n_sites, config.sites_per_batch):
            if stop_event.is_set():
                break

            batch_end = min(batch_start + config.sites_per_batch, n_sites)
            batch_site_ids = site_ids[batch_start:batch_end]

            work_items = [(sid, site_groups[sid]) for sid in batch_site_ids]

            # Parallel load
            channel_images = {ch: [] for ch in CHANNELS}
            batch_cells = []
            site_to_idx = {}
            idx = 0

            futures = {executor.submit(_load_site_worker, item): item[0] for item in work_items}

            for future in as_completed(futures):
                result = future.result()
                if result is not None:
                    site_id, images, site_df = result
                    for ch in CHANNELS:
                        channel_images[ch].append(images[ch])
                    batch_cells.append(site_df)
                    site_to_idx[site_id] = idx
                    idx += 1

            if not batch_cells:
                pbar.update(len(batch_site_ids))
                continue

            # Stack into batch arrays
            stacked = {ch: np.stack(channel_images[ch], axis=0) for ch in CHANNELS}
            cell_df = pl.concat(batch_cells)

            batch = SiteBatch(
                site_ids=list(site_to_idx.keys()),
                images=stacked,
                cell_metadata=cell_df,
                site_to_batch_idx=site_to_idx,
            )

            input_queue.put(batch)
            pbar.update(len(batch_site_ids))

    input_queue.put(None)  # sentinel


# =============================================================================
# GPU Processing
# =============================================================================


def process_batch_gpu(batch: SiteBatch, config: PipelineConfig) -> ProcessedBatch:
    """Crop a batch of sites on GPU (all 4 channels). No normalization — raw uint16."""
    cell_df = batch.cell_metadata

    if len(cell_df) == 0:
        crop_size = 2 * config.crop_half
        empty = np.array([], dtype=np.uint16).reshape(0, crop_size, crop_size)
        return ProcessedBatch(
            crops={ch: empty.copy() for ch in CHANNELS},
            cell_metadata=cell_df,
        )

    # Transfer raw uint16 images to GPU (no normalization)
    cp = _import_cupy()
    images_gpu = {}
    for ch in CHANNELS:
        images_gpu[ch] = cp.asarray(batch.images[ch])

    # Prepare crop coordinates
    y_coords = cp.asarray(np.round(cell_df["Nuclei_AreaShape_Center_Y"].to_numpy()).astype(np.int32))
    x_coords = cp.asarray(np.round(cell_df["Nuclei_AreaShape_Center_X"].to_numpy()).astype(np.int32))

    site_ids = cell_df["Metadata_SiteID"].to_list()
    image_indices = cp.asarray(
        [batch.site_to_batch_idx[sid] for sid in site_ids], dtype=cp.int32
    )

    # Crop all channels (raw uint16)
    crops = {}
    for ch in CHANNELS:
        crops_gpu = crop_cells_gpu(
            images_gpu[ch], y_coords, x_coords, image_indices, config.crop_half
        )
        crops[ch] = cp.asnumpy(crops_gpu)

    # Free GPU memory
    del images_gpu
    cp.get_default_memory_pool().free_all_blocks()

    return ProcessedBatch(crops=crops, cell_metadata=cell_df)


# =============================================================================
# Async Crop Writer
# =============================================================================


class AsyncCropWriter:
    """Accumulates crops per allele in a background thread, writes NPY on finish."""

    def __init__(self, output_dir: Path, num_threads: int = 8):
        self.output_dir = output_dir
        self.num_threads = num_threads
        self.write_queue: queue.Queue = queue.Queue()
        self.all_crops: dict[str, dict] = defaultdict(
            lambda: {ch: [] for ch in CHANNELS} | {"metadata_rows": []}
        )
        self.stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.total_crops = 0
        self._lock = threading.Lock()

    def start(self):
        self._thread = threading.Thread(target=self._accumulate_loop, daemon=True)
        self._thread.start()

    def add_crops(self, processed: ProcessedBatch):
        """Queue a processed batch for accumulation (non-blocking)."""
        self.write_queue.put(processed)
        with self._lock:
            self.total_crops += len(processed.cell_metadata)

    def _accumulate_loop(self):
        while not self.stop_event.is_set() or not self.write_queue.empty():
            try:
                processed = self.write_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            cell_df = processed.cell_metadata
            alleles = cell_df["Metadata_gene_allele"].to_list()

            for i, allele in enumerate(alleles):
                for ch in CHANNELS:
                    self.all_crops[allele][ch].append(processed.crops[ch][i])
                self.all_crops[allele]["metadata_rows"].append(
                    cell_df.row(i, named=True)
                )

            self.write_queue.task_done()

    def _save_allele(self, allele: str, data: dict) -> int:
        """Save one allele's crops + metadata atomically via .tmp + os.replace."""
        safe_name = allele.replace("/", "_").replace("\\", "_")
        allele_dir = self.output_dir / safe_name
        allele_dir.mkdir(parents=True, exist_ok=True)

        n = len(data["metadata_rows"])
        for ch in CHANNELS:
            arr = np.stack(data[ch], axis=0) if data[ch] else np.array([], dtype=np.uint16)
            final_npy = allele_dir / f"{ch}.npy"
            tmp_npy = allele_dir / f".{ch}.npy.tmp"
            with open(tmp_npy, "wb") as fh:
                np.save(fh, arr)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_npy, final_npy)

        # Save metadata parquet atomically
        meta_df = pl.DataFrame(data["metadata_rows"]).select([
            "Metadata_CellID",
            "Metadata_Plate",
            "Metadata_Well",
            "Metadata_Site",
            "Metadata_ImageNumber",
            "Metadata_ObjectNumber",
            "Nuclei_AreaShape_Center_X",
            "Nuclei_AreaShape_Center_Y",
        ])
        final_meta = allele_dir / "metadata.parquet"
        tmp_meta = allele_dir / ".metadata.parquet.tmp"
        meta_df.write_parquet(tmp_meta)
        os.replace(tmp_meta, final_meta)
        return n

    def finish(self) -> int:
        """Wait for accumulation, then write all alleles to disk in parallel."""
        self.stop_event.set()
        if self._thread:
            self._thread.join()

        n_alleles = len(self.all_crops)
        logger.info(f"Writing {n_alleles} alleles to disk...")

        with ThreadPoolExecutor(max_workers=self.num_threads) as executor:
            futures = {
                executor.submit(self._save_allele, allele, data): allele
                for allele, data in self.all_crops.items()
            }
            for future in as_completed(futures):
                future.result()

        logger.info(f"Crops saved: {self.output_dir}")
        return n_alleles


# =============================================================================
# Checkpointing
# =============================================================================


def partition_alleles_for_gpu(alleles: list[str], gpu_id: int, num_gpus: int) -> list[str]:
    """Deterministically assign disjoint Metadata_gene_allele subsets across GPU workers."""
    if num_gpus < 1:
        raise ValueError(f"num_gpus must be >= 1, got {num_gpus}")
    if not (0 <= gpu_id < num_gpus):
        raise ValueError(f"gpu_id must be in [0, {num_gpus}), got {gpu_id}")
    return [
        allele
        for allele in sorted(set(alleles))
        if int(hashlib.md5(allele.encode()).hexdigest(), 16) % num_gpus == gpu_id
    ]


def _is_allele_complete(output_dir: Path, allele: str, expected_rows: int) -> bool:
    """Return True iff metadata.parquet and all 4 .npy files exist with matching row count."""
    safe_name = allele.replace("/", "_").replace("\\", "_")
    allele_dir = output_dir / safe_name
    meta_path = allele_dir / "metadata.parquet"
    if not meta_path.is_file():
        return False
    for ch in CHANNELS:
        npy_path = allele_dir / f"{ch}.npy"
        if not npy_path.is_file():
            return False
    try:
        meta_rows = pl.read_parquet(meta_path).height
        if meta_rows != expected_rows:
            return False
        for ch in CHANNELS:
            arr = np.load(allele_dir / f"{ch}.npy", mmap_mode="r", allow_pickle=False)
            if arr.shape[0] != expected_rows:
                return False
    except Exception:
        return False
    return True


def _checkpoint_path(output_dir: Path, batch_id: str, gpu_id: int) -> Path:
    return output_dir / ".checkpoints" / f"{batch_id}_gpu{gpu_id}.json"


def load_checkpoint(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {"completed_alleles": [], "processed_cells": 0}


def save_checkpoint(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        json.dump(data, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# =============================================================================
# Main Pipeline
# =============================================================================


def run_pipeline(
    batch_id: str,
    gpu_id: int = 0,
    num_gpus: int = 1,
    resume: bool = False,
    limit_sites: int | None = None,
    config: PipelineConfig | None = None,
):
    """Run the GPU crop extraction pipeline for a batch."""
    _import_tifffile()
    cp = _import_cupy()

    if config is None:
        config = PipelineConfig()

    cp.cuda.Device(gpu_id).use()

    logger.info(f"{'='*70}")
    logger.info(f"GPU CROP EXTRACTION: {batch_id}")
    logger.info(f"  GPU: {gpu_id}/{num_gpus}  |  sites/batch: {config.sites_per_batch}  |  I/O threads: {config.num_io_threads}")
    logger.info(f"{'='*70}")

    # Load manifest
    manifest_path = CROP_MANIFEST_DIR / batch_id / "manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}. "
            f"Run: pixi run python pipeline/04_select_cells.py --batch {batch_id}"
        )

    manifest = pl.read_parquet(manifest_path)
    logger.info(f"Manifest: {len(manifest):,} cells, {manifest.select('Metadata_SiteID').n_unique():,} sites")

    # Multi-GPU disjoint allele assignment (prevents cross-GPU write races on shared allele dirs)
    if num_gpus > 1:
        all_alleles = manifest.select("Metadata_gene_allele").unique().to_series().to_list()
        partitions = [set(partition_alleles_for_gpu(all_alleles, g, num_gpus)) for g in range(num_gpus)]
        for i in range(num_gpus):
            for j in range(i + 1, num_gpus):
                assert not (partitions[i] & partitions[j]), "Allele partition overlap across GPU workers"
        my_alleles = sorted(partitions[gpu_id])
        manifest = manifest.filter(pl.col("Metadata_gene_allele").is_in(my_alleles))
        logger.info(f"GPU {gpu_id}: {len(my_alleles)} alleles, {len(manifest):,} cells")

    # Resume check: skip only alleles already durably and completely written on disk
    output_dir = SINGLE_CELL_CROPS_DIR / batch_id
    ckpt_path = _checkpoint_path(SINGLE_CELL_CROPS_DIR, batch_id, gpu_id)

    if resume:
        counts = manifest.group_by("Metadata_gene_allele").len()
        done_alleles = [
            row["Metadata_gene_allele"]
            for row in counts.iter_rows(named=True)
            if _is_allele_complete(output_dir, row["Metadata_gene_allele"], int(row["len"]))
        ]
        if done_alleles:
            manifest = manifest.filter(~pl.col("Metadata_gene_allele").is_in(done_alleles))
            logger.info(f"Resuming: {len(done_alleles)} alleles complete on disk, {len(manifest):,} cells remaining")

    if len(manifest) == 0:
        logger.info("No cells to process!")
        return

    # Limit sites for testing
    if limit_sites is not None:
        all_site_ids = manifest.select("Metadata_SiteID").unique().to_series().to_list()
        if limit_sites < len(all_site_ids):
            all_site_ids = all_site_ids[:limit_sites]
            manifest = manifest.filter(pl.col("Metadata_SiteID").is_in(all_site_ids))
            logger.info(f"Limited to {limit_sites} sites ({len(manifest):,} cells)")

    # Group by site
    site_groups: dict[str, pl.DataFrame] = {}
    for site_id in manifest.select("Metadata_SiteID").unique().to_series().to_list():
        site_groups[site_id] = manifest.filter(pl.col("Metadata_SiteID") == site_id)

    # Initialize writer
    crop_writer = AsyncCropWriter(output_dir, num_threads=config.num_write_threads)
    crop_writer.start()

    # Process by plate (no premature per-plate checkpoint before allele NPYs are flushed)
    plates = manifest.select("Metadata_Plate").unique().to_series().to_list()
    total_cells = 0

    for plate in plates:
        plate_t0 = time.time()
        plate_manifest = manifest.filter(pl.col("Metadata_Plate") == plate)
        plate_site_ids = plate_manifest.select("Metadata_SiteID").unique().to_series().to_list()
        plate_site_groups = {sid: site_groups[sid] for sid in plate_site_ids}

        logger.info(f"Plate: {plate} ({len(plate_site_groups)} sites, {len(plate_manifest):,} cells)")

        # Producer-consumer
        input_queue = queue.Queue(maxsize=config.queue_size)
        stop_event = threading.Event()
        pbar = tqdm(total=len(plate_site_groups), desc=f"  {plate}", unit="site", leave=False)

        producer = threading.Thread(
            target=producer_thread,
            args=(plate_site_groups, input_queue, stop_event, config, pbar),
        )
        producer.start()

        plate_cells = 0
        while True:
            batch = input_queue.get()
            if batch is None:
                break

            result = process_batch_gpu(batch, config)
            crop_writer.add_crops(result)
            plate_cells += len(result.cell_metadata)

        producer.join()
        pbar.close()

        total_cells += plate_cells
        elapsed = time.time() - plate_t0
        logger.info(f"  Done: {plate_cells:,} cells, {elapsed:.1f}s")

    # Finish writing durably BEFORE recording completion checkpoint
    n_alleles = crop_writer.finish()
    save_checkpoint(
        ckpt_path,
        {
            "completed_alleles": sorted(crop_writer.all_crops.keys()),
            "processed_cells": total_cells,
        },
    )

    # Report
    mem = get_gpu_memory_info()
    logger.info(f"{'='*70}")
    logger.info(f"PIPELINE COMPLETE: {batch_id}")
    logger.info(f"  Total cells: {total_cells:,}")
    logger.info(f"  Alleles: {n_alleles}")
    logger.info(f"  Output: {output_dir}")
    logger.info(f"  GPU mem: {mem['pool_used_mb']:.0f} MB used / {mem['device_total_mb']:.0f} MB total")
    logger.info(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(
        description="GPU-accelerated single-cell crop extraction"
    )
    parser.add_argument("--batch", type=str, help="Batch ID. Defaults to focus batches.")
    parser.add_argument("--batches", type=str, help="Comma-separated batch IDs")
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU ID (default: 0)")
    parser.add_argument("--num-gpus", type=int, default=1, help="Total GPUs (default: 1)")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--limit-sites", type=int, default=None, help="Limit sites for testing")
    parser.add_argument("--sites-per-batch", type=int, default=256, help="Sites per GPU batch")
    parser.add_argument("--io-threads", type=int, default=32, help="Parallel I/O threads")
    parser.add_argument("--queue-size", type=int, default=50, help="Prefetch queue size")

    args = parser.parse_args()

    if args.batch:
        batches = [args.batch]
    elif args.batches:
        batches = [b.strip() for b in args.batches.split(",")]
    else:
        batches = FOCUS_BATCHES

    config = PipelineConfig(
        sites_per_batch=args.sites_per_batch,
        queue_size=args.queue_size,
        num_io_threads=args.io_threads,
    )

    output_dirs = []
    for batch_id in batches:
        run_pipeline(
            batch_id=batch_id,
            gpu_id=args.gpu_id,
            num_gpus=args.num_gpus,
            resume=args.resume,
            limit_sites=args.limit_sites,
            config=config,
        )
        output_dirs.append(SINGLE_CELL_CROPS_DIR / batch_id)

    if output_dirs:
        from prot_loc_benchmark.provenance import record
        record(output_dirs=output_dirs)


if __name__ == "__main__":
    main()
