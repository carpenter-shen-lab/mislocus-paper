#!/usr/bin/env python3
"""Extract frozen DINO (natural-image) CLS embeddings from single-cell crops (issue #9).

Modelled on ``08b_extract_vit_embeddings.py`` (MorphEm), and reuses its
``build_cell_index`` and ``join_with_features``. Bag of channels: each 128x128
uint16 channel crop goes through the model on its own, and the per-channel CLS
embeddings are concatenated to ``dino_{gfp,dna,agp,mito}_*``. The GFP-only setting is
the ``dino_gfp_*`` column subset.

Input transform, the same for every channel, fixed before extraction:

1. per-crop max scaling to [0, 1] (x / max(x); an all-zero crop stays 0);
2. replicate to 3 channels;
3. bilinear resize to ``--image-size`` (224 for patch 16; use a multiple of 14 for DINOv2);
4. ImageNet mean/std normalization (the model's pretraining normalization).

The model is a timm DINO ViT (default ``vit_small_patch16_dinov3.lvd1689m``, ViT-S/16,
21.6M parameters, the same size as MorphEm's ViT-S/16). It is built with
``global_pool='token'`` and ``num_classes=0``, so the output is the final-norm CLS
token. The weights come from one pinned Hugging Face revision, and the safetensors
sha256 is checked before use. Inference runs in float32 (TF32 off) and eval mode.

Crops are read with ``os.pread`` at their ``.npy`` offsets, not through resident
mmaps, so DataLoader workers do not accumulate file pages.

Writes ``<output-base>/<batch>/embeddings.parquet`` (the 06 raw-embedding input:
released CellProfiler metadata via ``join_with_features`` + ``dino_*``) and
``extraction.json`` (model identity, transform, counts, timings).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

_spec = importlib.util.spec_from_file_location("extract_vit", REPO_ROOT / "pipeline/08b_extract_vit_embeddings.py")
extract_vit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(extract_vit)
build_cell_index, join_with_features = extract_vit.build_cell_index, extract_vit.join_with_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
logger = logging.getLogger("08e")

CHANNELS = ["gfp", "dna", "agp", "mito"]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PREFIX = "dino_"


def sha256(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CropReader(Dataset):
    """One item = all channels of one cell, (C, H, W) uint16, read with pread."""

    def __init__(self, files: list[str], file_index: np.ndarray, offsets: np.ndarray, shape: tuple[int, int]):
        self.files, self.file_index, self.offsets, self.shape = files, file_index, offsets, shape
        self.nbytes = shape[0] * shape[1] * 2
        self._fds: dict[int, int] = {}

    def __len__(self) -> int:
        return self.file_index.shape[0]

    def _fd(self, i: int) -> int:
        if i not in self._fds:
            if len(self._fds) > 256:
                for fd in self._fds.values():
                    os.close(fd)
                self._fds.clear()
            self._fds[i] = os.open(self.files[i], os.O_RDONLY)
        return self._fds[i]

    def __getitem__(self, idx: int) -> tuple[np.ndarray, int]:
        out = np.empty((self.file_index.shape[1], *self.shape), dtype=np.uint16)
        for c in range(self.file_index.shape[1]):
            buf = os.pread(self._fd(int(self.file_index[idx, c])), self.nbytes, int(self.offsets[idx, c]))
            if len(buf) != self.nbytes:
                raise IOError(f"short read: {self.files[self.file_index[idx, c]]}")
            out[c] = np.frombuffer(buf, dtype="<u2").reshape(self.shape)
        return out, idx


def collate_numpy(items: list[tuple[np.ndarray, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Stack in the worker and return plain numpy arrays.

    Batches then travel through the worker pipe as pickled bytes. Torch tensor sharing
    (fd passing or torch_shm_manager) binds AF_UNIX sockets in TMPDIR, which fails under
    the bounded supervisors' long per-job TMPDIR ("AF_UNIX path too long").
    """
    return np.stack([x for x, _ in items]), np.array([i for _, i in items], dtype=np.int64)


def compact_index(channel_cells: dict, channels: list[str]) -> tuple[list[str], np.ndarray, np.ndarray, tuple[int, int]]:
    """Turn 08b's per-channel (mmap, cell_idx, global_idx) lists into file/offset arrays."""
    files: list[str] = []
    lookup: dict[str, int] = {}
    n = len(channel_cells[channels[0]])
    file_index = np.empty((n, len(channels)), dtype=np.int32)
    offsets = np.empty((n, len(channels)), dtype=np.int64)
    shape = None
    for c, ch in enumerate(channels):
        for arr, cell_idx, global_idx in channel_cells[ch]:
            if arr.dtype != np.dtype("<u2") or arr.ndim != 3 or not arr.flags["C_CONTIGUOUS"]:
                raise ValueError(f"unexpected crop array {arr.filename}: {arr.dtype} {arr.shape}")
            if shape is None:
                shape = arr.shape[1:]
            elif arr.shape[1:] != shape:
                raise ValueError("crop shapes differ")
            name = str(arr.filename)
            if name not in lookup:
                lookup[name] = len(files)
                files.append(name)
            file_index[global_idx, c] = lookup[name]
            offsets[global_idx, c] = arr.offset + cell_idx * shape[0] * shape[1] * 2
    return files, file_index, offsets, shape


def transform(batch: torch.Tensor, image_size: int) -> torch.Tensor:
    """(B, C, H, W) int -> (B*C, 3, S, S) float32: per-crop max scale, 3x replicate, bilinear resize, ImageNet norm."""
    b, c, h, w = batch.shape
    x = batch.reshape(b * c, 1, h, w).float()
    peak = x.amax(dim=(2, 3), keepdim=True)
    x = torch.where(peak > 0, x / peak.clamp_min(1), torch.zeros_like(x))
    x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
    x = x.expand(-1, 3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def load_model(model_name: str, repo: str, revision: str, expected_sha256: str, device: str):
    import timm
    from huggingface_hub import hf_hub_download
    weights = Path(hf_hub_download(repo, "model.safetensors", revision=revision))
    digest = sha256(weights)
    if digest != expected_sha256:
        raise ValueError(f"weights sha256 {digest} != expected {expected_sha256}")
    model = timm.create_model(model_name, pretrained=True, num_classes=0, global_pool="token",
                              pretrained_cfg_overlay=dict(file=str(weights)))
    model.eval().to(device)
    identity = {"timm_model": model_name, "hf_repo": repo, "hf_revision": revision, "safetensors": str(weights),
                "safetensors_sha256": digest, "parameters": int(sum(p.numel() for p in model.parameters())),
                "embedding_dim": int(model.num_features), "global_pool": "token (final-norm CLS)",
                "license": model.pretrained_cfg.get("license"), "timm": timm.__version__, "torch": torch.__version__}
    return model, identity


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", required=True)
    p.add_argument("--crops-dir", type=Path, required=True, help="directory of <batch>/<allele>/{gfp,dna,agp,mito}.npy + metadata.parquet")
    p.add_argument("--model-name", default="vit_small_patch16_dinov3.lvd1689m")
    p.add_argument("--hf-repo", default="timm/vit_small_patch16_dinov3.lvd1689m")
    p.add_argument("--hf-revision", default="3bf4720a82ec2066db88137180ff1f83a675cef0")
    p.add_argument("--weights-sha256", default="2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--channels", default=",".join(CHANNELS))
    p.add_argument("--batch-size", type=int, default=256, help="cells per step (x channels images)")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--limit-cells", type=int, help="pilot: first N cells only (writes no 06 input)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-base", type=Path, required=True)
    return p.parse_args()


def main() -> None:
    a = parse_args()
    channels = [c.strip() for c in a.channels.split(",") if c.strip()]
    if not channels or set(channels) - set(CHANNELS):
        raise SystemExit(f"channels must be among {CHANNELS}")
    out_dir = a.output_base / a.batch
    target = out_dir / ("pilot.parquet" if a.limit_cells else "embeddings.parquet")
    if target.exists():
        raise FileExistsError(target)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    allele_dirs = sorted(d for d in (a.crops_dir / a.batch).iterdir() if d.is_dir())
    channel_cells, cell_ids, total = build_cell_index(allele_dirs, channels)
    files, file_index, offsets, shape = compact_index(channel_cells, channels)
    del channel_cells
    if a.limit_cells:
        file_index, offsets, cell_ids = file_index[:a.limit_cells], offsets[:a.limit_cells], cell_ids[:a.limit_cells]
    n = file_index.shape[0]
    logger.info("%s: %d alleles, %d cells, crops %s, channels %s", a.batch, len(allele_dirs), n, shape, channels)
    model, identity = load_model(a.model_name, a.hf_repo, a.hf_revision, a.weights_sha256, a.device)
    if a.image_size % model.patch_embed.patch_size[0]:
        raise ValueError("image size must be a multiple of the patch size")
    loader = DataLoader(CropReader(files, file_index, offsets, shape), batch_size=a.batch_size, shuffle=False,
                        num_workers=a.num_workers, collate_fn=collate_numpy, persistent_workers=a.num_workers > 0,
                        prefetch_factor=4 if a.num_workers > 0 else None)
    dim = identity["embedding_dim"]
    emb = np.zeros((n, len(channels), dim), dtype=np.float32)
    seen = np.zeros(n, dtype=bool)
    t1 = time.time()
    with torch.inference_mode():
        for step, (crops, idx) in enumerate(loader):
            x = transform(torch.from_numpy(crops.astype(np.int32)).to(a.device), a.image_size)
            y = model(x).float().reshape(crops.shape[0], len(channels), dim)
            emb[idx] = y.cpu().numpy()
            seen[idx] = True
            if step % 200 == 0:
                logger.info("step %d: %d/%d cells, %.0f images/s", step, int(seen.sum()), n,
                            seen.sum() * len(channels) / max(time.time() - t1, 1e-9))
    if not seen.all() or not np.isfinite(emb).all():
        raise ValueError("missing or nonfinite embeddings")
    seconds = time.time() - t1
    columns = [f"{PREFIX}{ch}_{i}" for ch in channels for i in range(dim)]
    flat = emb.reshape(n, -1)
    emb_df = pl.DataFrame({c: flat[:, i] for i, c in enumerate(columns)}).with_columns(
        pl.Series("metadata_cell_id", cell_ids))
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt = {"batch": a.batch, "crops_dir": str(a.crops_dir / a.batch), "alleles": len(allele_dirs),
               "crop_cells": n, "crop_shape": list(shape), "channels": channels, "model": identity,
               "transform": {"scaling": "per-crop max to [0,1] (x / max(x); zero crop stays 0)",
                             "channels_to_rgb": "replicate grayscale to 3 channels",
                             "resize": f"bilinear (align_corners=False) to {a.image_size}x{a.image_size}",
                             "normalize": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
                             "precision": "float32, TF32 disabled, eval/inference_mode"},
               "batch_size_cells": a.batch_size, "inference_seconds": seconds,
               "images_per_second": n * len(channels) / seconds, "pilot": bool(a.limit_cells)}
    if a.limit_cells:
        emb_df.write_parquet(target)
    else:
        result = join_with_features(emb_df, a.batch, feat_col_prefix=PREFIX)
        if result is None or result.height == 0:
            raise SystemExit("join with released metadata produced no cells")
        result.write_parquet(target)
        receipt.update(joined_cells=result.height, dropped_not_in_released=n - result.height,
                       metadata_source=str(extract_vit.INTERIM_DIR / "cellprofiler" / a.batch / "features.parquet"))
    receipt.update(output=str(target), output_sha256=sha256(target), total_seconds=time.time() - t0)
    (out_dir / ("pilot.json" if a.limit_cells else "extraction.json")).write_text(json.dumps(receipt, indent=1) + "\n")
    logger.info("wrote %s (%.0f images/s)", target, receipt["images_per_second"])


if __name__ == "__main__":
    main()
