"""Single-cell crop helpers for paired reference/variant panels (issue #20).

Ported from the benchmark's ``viz/imaging.py`` (``load_allele_crops``,
``render_merged_crop``, ``plot_crop_2x2``), without its config-bound paths and
TIFF helpers: here the crop root is always an explicit argument.

Crop layout: ``<root>/<batch>/<folder>/{dna,gfp,agp,mito}.npy`` with shape
(N, 128, 128) uint16 (raw intensities) and ``metadata.parquet`` whose rows are
aligned with the arrays. The reference is stored under the gene folder, the
variant under the allele folder; each folder holds all four timepoints T1-T4.

Display rules for the paired panels:
* one display window per channel, the 1st-99.5th percentile of the pooled
  pixels of every displayed cell of an allele (reference and variant, all
  batches), so the two sides are never rescaled independently;
* GFP grayscale for the main figure; composite DNA blue, GFP green, AGP magenta.
"""

from __future__ import annotations

import hashlib
import textwrap
from pathlib import Path

import numpy as np
import polars as pl

CHANNELS = ("dna", "gfp", "agp", "mito")
CROP_SIZE = 128
WINDOW_PERCENTILES = (1.0, 99.5)

# Crop metadata column -> predictions.parquet column (the exact T4 test cells).
CELL_KEY = {
    "Metadata_Plate": "Metadata_Plate",
    "Metadata_Well": "Metadata_well_position",
    "Metadata_ImageNumber": "Metadata_ImageNumber",
    "Metadata_ObjectNumber": "Metadata_ObjectNumber",
}

# Composite colours (RGB weights): DNA blue, GFP green, AGP magenta (weight 0.55).
COMPOSITE_RGB = {
    "dna": np.array([0.0, 0.0, 1.0]),
    "gfp": np.array([0.0, 1.0, 0.0]),
    "agp": np.array([0.55, 0.0, 0.55]),  # magenta at reduced weight so GFP stays readable
}

# Original 4-channel merge of imaging.py (kept for parity of the ported helpers).
_MERGE_RGB = {
    "dna": np.array([0.0, 0.0, 1.0]),
    "gfp": np.array([0.396, 0.996, 0.031]),
    "agp": np.array([1.0, 1.0, 0.0]),
    "mito": np.array([1.0, 0.0, 0.0]),
}
_MERGE_WEIGHTS = {"gfp": 0.8, "dna": 0.5, "agp": 0.6, "mito": 0.5}


# ── Loading and joining ─────────────────────────────────────────────────────

def load_allele_crops(root: str | Path, batch: str, folder: str) -> tuple[dict[str, np.ndarray], pl.DataFrame]:
    """Memory-mapped 4-channel crops and metadata of one crop folder.

    Returns ``(crops, meta)``; ``crops[ch]`` is (N, 128, 128) uint16 and
    ``meta`` gains ``crop_index`` (row position in the arrays).
    """
    base = Path(root) / batch / folder
    crops = {ch: np.load(base / f"{ch}.npy", mmap_mode="r") for ch in CHANNELS}
    meta = pl.read_parquet(base / "metadata.parquet").with_row_index("crop_index")
    sizes = {ch: a.shape for ch, a in crops.items()}
    if any(s != (meta.height, CROP_SIZE, CROP_SIZE) for s in sizes.values()):
        raise ValueError(f"{base}: array shapes {sizes} do not match {meta.height} metadata rows")
    return crops, meta


def join_test_cells(meta: pl.DataFrame, test_cells: pl.DataFrame) -> tuple[pl.DataFrame, float]:
    """Inner-join crop metadata to test cells on (plate, well, image, object).

    ``test_cells`` uses the predictions.parquet column names. Returns the joined
    crop rows (with ``crop_index`` and every ``test_cells`` column) and the join
    rate: the fraction of distinct test cells that have a crop.
    """
    keys = list(CELL_KEY)
    right = test_cells.rename({v: k for k, v in CELL_KEY.items()})
    for k in keys[2:]:
        right = right.with_columns(pl.col(k).cast(pl.Int64))
    left = meta.with_columns([pl.col(k).cast(pl.Int64) for k in keys[2:]])
    if left.select(keys).is_duplicated().any():
        raise ValueError("Duplicate cell keys in crop metadata")
    n_test = right.select(keys).unique().height
    joined = left.join(right, on=keys, how="inner")
    rate = joined.select(keys).unique().height / n_test if n_test else float("nan")
    return joined, rate


# ── Seeding ─────────────────────────────────────────────────────────────────

def derived_seed(seed: int, *parts: object) -> int:
    """Stable 64-bit seed from a base seed and identifying parts (order-independent of call history)."""
    text = "\x1f".join([str(int(seed)), *map(str, parts)])
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")


def sample_cells(cells: pl.DataFrame, k: int, seed: int, *parts: object, id_column: str = "Metadata_CellID") -> pl.DataFrame:
    """Seeded draw of ``k`` cells (all if fewer), independent of input row order.

    Rows are sorted by ``id_column`` first; the generator is seeded from
    ``derived_seed(seed, *parts)``. The draw is returned in sorted id order.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    ordered = cells.sort(id_column)
    if ordered[id_column].is_duplicated().any():
        raise ValueError(f"Duplicate {id_column}")
    n = ordered.height
    if n <= k:
        return ordered
    rng = np.random.default_rng(derived_seed(seed, *parts))
    idx = np.sort(rng.choice(n, size=k, replace=False))
    return ordered[idx.tolist()]


def select_per_cell(table: pl.DataFrame, n: int, seed: int, *, cell_column: str = "confusion",
                    order: tuple[str, ...] = ("FN", "TP", "FP", "TN")) -> pl.DataFrame:
    """Seeded pick of ``n`` alleles per confusion cell, preferring genes not used yet.

    Cells are filled in ``order`` (scarcest first) from one generator seeded
    with ``seed``; within a cell the alleles (sorted by name) are shuffled and
    taken greedily, first those whose gene is not yet in the selection, then
    the rest. Cells with fewer than ``n`` alleles keep all of them.
    """
    rng = np.random.default_rng(seed)
    used: set[str] = set()
    picked = []
    for cell in order:
        pool = table.filter(pl.col(cell_column) == cell).sort("allele")
        alleles, genes = pool["allele"].to_list(), pool["gene"].to_list()
        shuffled = [alleles[i] for i in rng.permutation(len(alleles))]
        gene_of = dict(zip(alleles, genes))
        chosen: list[str] = []
        for prefer_new in (True, False):
            for allele in shuffled:
                if len(chosen) == n:
                    break
                if allele in chosen or (prefer_new and (gene_of[allele] in used
                                                        or gene_of[allele] in {gene_of[a] for a in chosen})):
                    continue
                chosen.append(allele)
        used |= {gene_of[a] for a in chosen}
        picked += [(cell, rank, allele) for rank, allele in enumerate(chosen)]
    frame = pl.DataFrame(picked, schema=[cell_column, "pick", "allele"], orient="row")
    return frame.join(table.drop(cell_column), on="allele", how="left")


# ── Display ─────────────────────────────────────────────────────────────────

def display_window(stacks: list[np.ndarray] | np.ndarray,
                   percentiles: tuple[float, float] = WINDOW_PERCENTILES) -> tuple[float, float]:
    """One (lo, hi) window over the pooled pixels of every given crop stack."""
    arrays = [stacks] if isinstance(stacks, np.ndarray) else list(stacks)
    pixels = np.concatenate([np.asarray(a, dtype=np.float64).ravel() for a in arrays if np.size(a)])
    if not pixels.size:
        raise ValueError("No pixels for the display window")
    lo, hi = np.percentile(pixels, percentiles)
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def apply_window(image: np.ndarray, window: tuple[float, float]) -> np.ndarray:
    """Linear rescale of ``image`` to [0, 1] with the given (lo, hi), clipped."""
    lo, hi = window
    return np.clip((np.asarray(image, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)


def display_gfp(image: np.ndarray, window: tuple[float, float], display: str = "shared", *, gamma: float = 0.5,
                floor: float | None = None) -> np.ndarray:
    """GFP tile in [0, 1] under one of the paired-panel display rules.

    * ``shared``: the shared window, linear (the default panels).
    * ``gamma``: the shared window, then ``x ** gamma``.
    * ``percell``: the crop's own 1st-99.5th percentile window (the blinded-scoring rule of issue #34); a crop whose
      99.5th percentile is below ``floor`` (raw intensity) is shown on the shared window instead.
    """
    if display == "shared":
        return apply_window(image, window)
    if display == "gamma":
        return apply_window(image, window) ** gamma
    if display == "percell":
        lo, hi = np.percentile(np.asarray(image, dtype=np.float64), WINDOW_PERCENTILES)
        if floor is not None and hi < floor:
            return apply_window(image, window)
        return apply_window(image, (float(lo), float(hi if hi > lo else lo + 1.0)))
    raise ValueError(f"unknown display {display!r}")


def render_composite(crop: dict[str, np.ndarray], windows: dict[str, tuple[float, float]]) -> np.ndarray:
    """(H, W, 3) composite: DNA blue, GFP green, AGP magenta, each with its shared window."""
    shape = np.shape(crop["gfp"])
    rgb = np.zeros((*shape, 3))
    for ch, colour in COMPOSITE_RGB.items():
        rgb += apply_window(crop[ch], windows[ch])[..., None] * colour
    return np.clip(rgb, 0.0, 1.0)


# ── Ported single-crop helpers (per-crop p0.1/p99.9 normalisation, QC only) ──

def render_merged_crop(crops: dict[str, np.ndarray], cell_idx: int) -> np.ndarray:
    """Additive 4-channel RGB blend of one cell -> (128, 128, 3), per-crop p0.1/p99.9 normalised.

    QC helper ported unchanged in behaviour; the paired panels use
    ``render_composite`` with shared windows instead.
    """
    rgb = np.zeros((CROP_SIZE, CROP_SIZE, 3))
    for ch in CHANNELS:
        crop = np.asarray(crops[ch][cell_idx], dtype=np.float64)
        lo, hi = np.percentile(crop, [0.1, 99.9])
        norm = np.clip((crop - lo) / max(hi - lo, 1e-8), 0, 1)
        rgb += (norm * _MERGE_WEIGHTS[ch])[:, :, None] * _MERGE_RGB[ch]
    return np.clip(rgb, 0, 1)


def plot_crop_2x2(crops: dict[str, np.ndarray], cell_idx: int):
    """4-channel crop of one cell in a 2x2 grid (per-crop p0.1/p99.9), QC helper."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    colours = {"dna": "#0000FF", "gfp": "#65fe08", "agp": "#FFFF00", "mito": "#FF0000"}
    fig, axes = plt.subplots(2, 2, figsize=(6, 6))
    for ax, ch in zip(axes.flat, CHANNELS):
        crop = np.asarray(crops[ch][cell_idx], dtype=np.float64)
        lo, hi = np.percentile(crop, [0.1, 99.9])
        ax.imshow(crop, cmap=LinearSegmentedColormap.from_list(ch, ["#000", colours[ch]]), vmin=lo, vmax=hi)
        ax.set_title(ch.upper(), fontsize=11, fontweight="bold")
        ax.axis("off")
    fig.tight_layout()
    return fig


# ── Paired panel figure ─────────────────────────────────────────────────────

def paired_panel_figure(rows: list[dict], mode: str = "gfp", *, tile: float = 0.62, label_width: float = 3.4,
                        left_title: str = "Reference", right_title: str = "Variant", title: str | None = None,
                        group_key: str | None = None, label_fontsize: float = 6.2, label_family: str = "monospace",
                        header_fontsize: float = 10, display: str = "shared", gamma: float = 0.5,
                        floor_factor: float | None = None):
    """One figure row per entry of ``rows``: left crops | gap | right crops.

    Each row dict has ``left`` and ``right`` (dicts channel -> (n, H, W)),
    ``windows`` (channel -> (lo, hi)) and ``label`` (text, may be empty).
    ``mode`` is 'gfp' (grayscale GFP) or 'composite'; ``display`` (gfp only) is a rule of ``display_gfp``, with the
    percell floor at ``floor_factor`` times the low end of the row's shared GFP window (the allele background). Rows sharing
    ``row[group_key]`` are separated from other groups by a thin rule.
    """
    import matplotlib.pyplot as plt

    if mode not in {"gfp", "composite"}:
        raise ValueError("mode must be gfp or composite")
    if display != "shared" and mode != "gfp":
        raise ValueError("display rules other than 'shared' are for mode gfp")
    if not rows:
        raise ValueError("No rows")
    k = max(max(len(r["left"]["gfp"]), len(r["right"]["gfp"])) for r in rows)
    n_cols = 2 * k + 1  # one spacer column
    width = label_width + tile * n_cols + 0.2
    wrapped = textwrap.fill(title, width=int(width * 13)) if title else ''
    header = 0.45 + (0.18 * (wrapped.count('\n') + 1) + 0.12 if title else 0)
    height = tile * len(rows) + header + 0.1
    fig = plt.figure(figsize=(width, height))
    x0 = label_width / width
    y_top = 1 - header / height
    tw, th = tile / width, tile / height
    pad = 0.04
    fig.text(x0 + k * tw / 2, y_top + 0.12 / height, left_title, ha="center", va="bottom", fontsize=header_fontsize, fontweight="bold")
    fig.text(x0 + (k + 1 + k / 2) * tw, y_top + 0.12 / height, right_title, ha="center", va="bottom",
             fontsize=header_fontsize, fontweight="bold")
    if title:
        fig.text(0.01, 1 - 0.08 / height, wrapped, ha="left", va="top", fontsize=9)
    previous = None
    for i, row in enumerate(rows):
        y = y_top - (i + 1) * th
        group = row.get(group_key) if group_key else None
        if group_key and previous is not None and group != previous:
            fig.add_artist(plt.Line2D([0.005, 0.995], [y + th, y + th], color="0.4", linewidth=0.8))
        previous = group
        fig.text(0.008, y + th / 2, row.get("label", ""), ha="left", va="center", fontsize=label_fontsize, family=label_family)
        for side, offset in (("left", 0), ("right", k + 1)):
            stack = row[side]
            for j in range(len(stack["gfp"])):
                ax = fig.add_axes([x0 + (offset + j) * tw + pad * tw, y + pad * th, tw * (1 - 2 * pad), th * (1 - 2 * pad)])
                if mode == "gfp":
                    tile_ = (apply_window(stack["gfp"][j], row["windows"]["gfp"]) if display == "shared" else
                             display_gfp(stack["gfp"][j], row["windows"]["gfp"], display, gamma=gamma,
                                         floor=None if floor_factor is None else floor_factor * row["windows"]["gfp"][0]))
                    ax.imshow(tile_, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                else:
                    ax.imshow(render_composite({ch: stack[ch][j] for ch in COMPOSITE_RGB}, row["windows"]),
                              interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
    return fig
