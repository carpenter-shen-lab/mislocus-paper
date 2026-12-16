"""Image quality metrics for microscopy images.

Computes 9 metrics on any 2D array (cell crop or site TIFF, any size).
No thresholds — returns raw metric values for the caller to interpret.

Metrics:
    focus_score        — Normalized variance (var/mean). Low = blurry.
    snr                — (P95 - median) / bg_std. Low = weak signal.
    entropy            — Shannon entropy of intensity histogram. High = noisy/artifacts.
    cv                 — Coefficient of variation (std/mean). Low = flat/uniform.
    fg_bg_ratio        — mean(P>75) / mean(P<25). Low = no foreground separation.
    power_log_log_slope — Slope of log-log power spectrum. Less negative = more blur.
    local_focus_score  — Mean normalized variance across tiles. Low = uniformly blurry.
    percent_maximal    — % pixels at image max. High = saturation.
    percent_minimal    — % pixels at image min. High = underexposure.

References:
    - Bray et al. 2012: CellProfiler FocusScore, PowerLogLogSlope
    - Caicedo et al. 2017: percentile-based SNR for Cell Painting
    - Singh et al. 2015: entropy for artifact detection
"""

from __future__ import annotations

import numpy as np
from scipy.stats import entropy as scipy_entropy

__all__ = ["compute_image_quality", "compute_qc_metrics", "flag_image"]


def compute_image_quality(img: np.ndarray) -> dict[str, float]:
    """Compute all image quality metrics on a single 2D image.

    Parameters
    ----------
    img : np.ndarray
        2-D array of any size (uint16, float32, etc.). Single channel.

    Returns
    -------
    dict with 9 metric keys (all float values).
    """
    if img.ndim != 2:
        raise ValueError(f"Expected 2D image, got shape {img.shape}")

    img_f = img.astype(np.float64)
    mean_val = float(np.mean(img_f))

    return {
        "focus_score": _focus_score(img_f, mean_val),
        "snr": _snr(img_f),
        "entropy": _entropy(img_f),
        "cv": _cv(img_f, mean_val),
        "fg_bg_ratio": _fg_bg_ratio(img_f),
        "power_log_log_slope": _power_log_log_slope(img_f),
        "local_focus_score": _local_focus_score(img_f),
        "percent_maximal": _percent_maximal(img),
        "percent_minimal": _percent_minimal(img),
    }


# ── Individual metric functions ───────────────────────────────────────────


def _focus_score(img_f: np.ndarray, mean_val: float) -> float:
    """Normalized variance: var(image) / mean(image). CellProfiler convention."""
    return float(np.var(img_f) / mean_val) if mean_val > 0 else 0.0


def _snr(img_f: np.ndarray) -> float:
    """Signal-to-noise: (P95 - median) / std(background pixels < P25)."""
    median = np.median(img_f)
    p95 = np.percentile(img_f, 95)
    p25 = np.percentile(img_f, 25)
    bg_mask = img_f < p25
    bg_std = float(np.std(img_f[bg_mask])) if bg_mask.sum() > 100 else float(np.std(img_f))
    return float((p95 - median) / bg_std) if bg_std > 0 else 0.0


def _entropy(img_f: np.ndarray) -> float:
    """Shannon entropy of rescaled intensity histogram (256 bins)."""
    rng = img_f.max() - img_f.min()
    if rng < 1e-10:
        return 0.0
    img_norm = ((img_f - img_f.min()) / rng * 255).astype(np.uint8)
    hist, _ = np.histogram(img_norm, bins=256, range=(0, 256))
    hist = hist / hist.sum()
    return float(scipy_entropy(hist + 1e-10))


def _cv(img_f: np.ndarray, mean_val: float) -> float:
    """Coefficient of variation: std / mean. Low = flat/uniform."""
    return float(np.std(img_f) / mean_val) if mean_val > 0 else 0.0


def _fg_bg_ratio(img_f: np.ndarray) -> float:
    """Foreground/background ratio: mean(pixels > P75) / mean(pixels < P25)."""
    p25 = np.percentile(img_f, 25)
    p75 = np.percentile(img_f, 75)
    bg_mask = img_f < p25
    fg_mask = img_f > p75
    bg_mean = float(np.mean(img_f[bg_mask])) if bg_mask.sum() > 0 else 1e-10
    fg_mean = float(np.mean(img_f[fg_mask])) if fg_mask.sum() > 0 else 0.0
    return fg_mean / max(bg_mean, 1e-10)


def _power_log_log_slope(img_f: np.ndarray) -> float:
    """Slope of the log-log power spectrum (CellProfiler PowerLogLogSlope).

    More negative = sharper. Less negative (closer to 0) = more blur.
    """
    fft = np.fft.fft2(img_f)
    fft_shift = np.fft.fftshift(fft)
    power = np.abs(fft_shift) ** 2

    h, w = img_f.shape
    cy, cx = h // 2, w // 2

    # Radial average of power spectrum
    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2).astype(int)
    max_r = min(cy, cx)

    radial_sum = np.bincount(r.ravel(), weights=power.ravel(), minlength=max_r + 1)[:max_r + 1]
    radial_count = np.bincount(r.ravel(), minlength=max_r + 1)[:max_r + 1]

    # Avoid division by zero; skip DC component (freq=0)
    valid = (radial_count > 0) & (radial_sum > 0)
    valid[0] = False  # skip DC
    freqs = np.arange(max_r + 1)

    log_freq = np.log10(freqs[valid])
    log_power = np.log10(radial_sum[valid] / radial_count[valid])

    if len(log_freq) < 2:
        return 0.0

    slope, _ = np.polyfit(log_freq, log_power, 1)
    return float(slope)


def _local_focus_score(img_f: np.ndarray) -> float:
    """Mean normalized variance across non-overlapping tiles.

    Tile size adapts to image dimensions (max(shape)//8, clamped to [8, 64]).
    """
    tile_size = min(max(max(img_f.shape) // 8, 8), 64)
    h, w = img_f.shape
    scores = []
    for y0 in range(0, h - tile_size + 1, tile_size):
        for x0 in range(0, w - tile_size + 1, tile_size):
            tile = img_f[y0 : y0 + tile_size, x0 : x0 + tile_size]
            m = np.mean(tile)
            if m > 0:
                scores.append(float(np.var(tile) / m))
    return float(np.mean(scores)) if scores else 0.0


def _percent_maximal(img: np.ndarray) -> float:
    """Percentage of pixels at the image's maximum value."""
    return 100.0 * float(np.sum(img == img.max())) / img.size


def _percent_minimal(img: np.ndarray) -> float:
    """Percentage of pixels at the image's minimum value."""
    return 100.0 * float(np.sum(img == img.min())) / img.size


# ── Backward-compatible wrappers ─────────────────────────────────────────

# QC thresholds (v0.1, validated on PIGN edge wells 2026-03-07)
FOCUS_THRESH = 5.0
SNR_THRESH = 2.9
ENTROPY_THRESH = 3.0


def compute_qc_metrics(img: np.ndarray) -> dict[str, float]:
    """Compute the 5 original per-crop QC metrics.

    Thin wrapper around ``compute_image_quality`` that returns only the
    5 metrics used by the crop QC notebooks (focus_score, snr, entropy,
    cv, fg_bg_ratio).
    """
    all_metrics = compute_image_quality(img)
    return {k: all_metrics[k] for k in ("focus_score", "snr", "entropy", "cv", "fg_bg_ratio")}


def flag_image(metrics: dict[str, float]) -> dict[str, bool]:
    """Apply fixed QC thresholds to per-crop metrics.

    Returns dict with keys: flag_focus, flag_snr, flag_entropy, flagged.
    """
    flag_focus = metrics["focus_score"] < FOCUS_THRESH
    flag_snr = metrics["snr"] < SNR_THRESH
    flag_entropy = metrics["entropy"] > ENTROPY_THRESH
    return {
        "flag_focus": flag_focus,
        "flag_snr": flag_snr,
        "flag_entropy": flag_entropy,
        "flagged": flag_focus or flag_snr or flag_entropy,
    }
