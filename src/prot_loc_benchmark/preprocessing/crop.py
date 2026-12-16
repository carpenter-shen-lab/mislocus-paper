"""GPU-accelerated operations for image normalization and cell cropping.

Provides two main operations:

1. normalize_batch_gpu: Per-image [0,1] normalization using min/p99 rescaling
   (used for visualization only — NOT applied during crop extraction)
2. crop_cells_gpu: Extract 128x128 crops via GPU advanced indexing (single kernel)

Both functions operate on 3D tensors (N, H, W) and process all images/cells
in one GPU operation via broadcasting — no Python loops over images.
"""



from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cupy as cp


def _import_cupy():
    try:
        import cupy as cp
    except ImportError as exc:
        raise ImportError(
            "cupy is required for GPU crop extraction; install the 'raw-qc' optional extra "
            "(e.g. `pip install -e '.[raw-qc]'`)."
        ) from exc
    return cp


def normalize_batch_gpu(
    batch_gpu: "cp.ndarray",
    percentile: float = 99.0,
) -> "cp.ndarray":
    """Normalize a batch of images to [0, 1] using per-image min/percentile rescaling.

    For each image: vmin = min(image), vmax = percentile(image, p).
    Linearly rescale [vmin, vmax] -> [0, 1] and clip. Matches skimage.exposure.rescale_intensity.

    Parameters
    ----------
    batch_gpu : cp.ndarray
        Batch of images on GPU, shape (N, H, W), any dtype
    percentile : float
        Upper percentile for normalization (default: 99.0)

    Returns
    -------
    cp.ndarray
        Normalized batch, shape (N, H, W), dtype float32, values in [0, 1]
    """
    cp = _import_cupy()

    N = batch_gpu.shape[0]
    batch_f64 = batch_gpu.astype(cp.float64)

    # Per-image min: (N,) -> (N, 1, 1)
    vmins = cp.min(batch_f64, axis=(1, 2), keepdims=True)

    # Per-image percentile: reshape to (N, H*W), compute along axis=1
    batch_flat = batch_f64.reshape(N, -1)
    vmaxs = cp.percentile(batch_flat, percentile, axis=1).reshape(N, 1, 1)

    # Avoid division by zero
    denom = vmaxs - vmins
    denom = cp.where(denom <= 0, 1.0, denom)

    # Rescale and clip
    normalized = (batch_f64 - vmins) / denom
    normalized = cp.clip(normalized, 0.0, 1.0)

    return normalized.astype(cp.float32)


def crop_cells_gpu(
    images_gpu: "cp.ndarray",
    y_coords: "cp.ndarray",
    x_coords: "cp.ndarray",
    image_indices: "cp.ndarray",
    crop_half: int = 64,
) -> "cp.ndarray":
    """Extract 128x128 cell crops using GPU advanced indexing.

    Uses meshgrid broadcasting to construct index arrays for all M crops
    simultaneously, then extracts them in a single GPU gather operation.

    Parameters
    ----------
    images_gpu : cp.ndarray
        Source images on GPU, shape (N, H, W), any dtype (uint16, float32, etc.)
    y_coords : cp.ndarray
        Y center coordinates for each cell, shape (M,), int32
    x_coords : cp.ndarray
        X center coordinates for each cell, shape (M,), int32
    image_indices : cp.ndarray
        Source image index for each cell, shape (M,), int
    crop_half : int
        Half of crop size (default: 64 for 128x128 crops)

    Returns
    -------
    cp.ndarray
        Cropped patches, shape (M, crop_size, crop_size), same dtype as input
    """
    cp = _import_cupy()

    M = len(y_coords)
    crop_size = 2 * crop_half

    # Local grid offsets: (crop_size, crop_size)
    grid_y, grid_x = cp.meshgrid(
        cp.arange(-crop_half, crop_half, dtype=cp.int32),
        cp.arange(-crop_half, crop_half, dtype=cp.int32),
        indexing="ij",
    )

    # Broadcast to (M, crop_size, crop_size)
    idx_y = y_coords[:, None, None] + grid_y[None, :, :]
    idx_x = x_coords[:, None, None] + grid_x[None, :, :]
    idx_batch = cp.broadcast_to(
        image_indices[:, None, None].astype(cp.int64),
        (M, crop_size, crop_size),
    )

    # Single gather operation
    return images_gpu[idx_batch, idx_y.astype(cp.int64), idx_x.astype(cp.int64)]


def get_gpu_memory_info() -> dict:
    """Get current GPU memory usage in MB."""
    cp = _import_cupy()
    device = cp.cuda.Device()
    free_mem, total_mem = device.mem_info
    pool = cp.get_default_memory_pool()
    return {
        "pool_used_mb": pool.used_bytes() / (1024**2),
        "device_free_mb": free_mem / (1024**2),
        "device_total_mb": total_mem / (1024**2),
    }
