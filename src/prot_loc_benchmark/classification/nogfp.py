"""Context-only (no-GFP) feature selections (issue #29).

A NOGFP setting is the parent representation's all-channel (ALL) feature set minus
every feature that uses the protein (GFP) channel. It is pure column selection over
an already-preprocessed released payload: nothing here reads, rewrites or
re-normalizes feature values, and the cells are the parent's cells.

Why selection on the processed ALL matrix equals preprocessing the context-only
columns on their own (``pipeline/06_preprocess_profiles.py``):

* **CellProfiler.** Every step is per feature (NaN-feature drop, variant-feature
  selection, per-plate RobustMAD, clipping, blocklists, variance threshold) or per
  cell, except decorrelation, which is GFP-aware: it runs one pass within GFP
  features and one within non-GFP features (``"GFP" in name``), so no non-GFP
  feature was ever removed because of a GFP feature. The one cross-feature row
  step, dropping cells with any NaN, is held fixed on purpose: NOGFP keeps the
  ALL cells so the comparison is on identical cells.
* **Bag-of-channels embeddings** (MorphEm ``ViT_{ch}_{i}``, DINOv3
  ``dino_{ch}_{i}``). Per-channel CLS embeddings are concatenated, then 06's
  deep-embedding route runs on the concatenation: well floor (per cell), NaN drop,
  per-plate RobustMAD, zero-std drop and clipping (per feature), and single-pass
  decorrelation, which removed nothing in any batch (all ``4 x dim`` columns
  survive). A correlation threshold that removes nothing from a set removes nothing
  from any subset, so the NOGFP slice equals 06 on the DNA/AGP/Mito blocks.

GFP involvement is decided by a deliberately broad rule: a column uses GFP if
``"gfp"`` occurs anywhere in its name, case-insensitively. That catches the GFP
intensity, texture, granularity, radial-distribution and location features and
every correlation/colocalization feature that pairs GFP with another channel
(``Correlation_{Correlation,K,Manders,RWC,Overlap,Costes}_X_GFP`` in either order).
The selection is cross-checked against the parent's declared ``GFP`` channel: ALL
minus NOGFP must equal it exactly.
"""
from __future__ import annotations

import re

NOGFP_CHANNEL = "NOGFP"
CONTEXT_CHANNELS = ("DNA", "AGP", "Mito")
_EMBEDDING_PREFIXES = ("ViT", "dino")


def uses_gfp(name: str) -> bool:
    """True if a feature column involves the GFP channel (broad, case-insensitive)."""
    return "gfp" in name.lower()


def nogfp_columns(all_columns: list[str]) -> list[str]:
    """ALL minus every GFP-involving column, in the declared ALL order."""
    return [c for c in all_columns if not uses_gfp(c)]


def embedding_layout(all_columns: list[str]) -> tuple[str, int, list[str]]:
    """Return (prefix, dim, channel order) of a bag-of-channels embedding.

    Requires contiguous blocks ``{prefix}_{channel}_{0..dim-1}`` of equal size,
    one per channel, each indexed 0..dim-1 in order.
    """
    pattern = re.compile(r"^(%s)_(gfp|dna|agp|mito)_(\d+)$" % "|".join(_EMBEDDING_PREFIXES))
    blocks: list[list] = []
    prefixes = set()
    for column in all_columns:
        match = pattern.match(column)
        if not match:
            raise ValueError(f"Not a bag-of-channels embedding column: {column!r}")
        prefix, channel, index = match.group(1), match.group(2), int(match.group(3))
        prefixes.add(prefix)
        if not blocks or blocks[-1][0] != channel:
            if any(b[0] == channel for b in blocks):
                raise ValueError(f"Channel block {channel!r} is not contiguous")
            blocks.append([channel, 0])
        if index != blocks[-1][1]:
            raise ValueError(f"Channel block {channel!r} is not indexed 0..dim-1 in order at {column!r}")
        blocks[-1][1] += 1
    if len(prefixes) != 1 or len(blocks) != 4 or {b[0] for b in blocks} != {"gfp", "dna", "agp", "mito"}:
        raise ValueError("Expected one prefix and four channel blocks gfp/dna/agp/mito")
    dims = {b[1] for b in blocks}
    if len(dims) != 1:
        raise ValueError(f"Unequal channel block sizes: {blocks}")
    return prefixes.pop(), dims.pop(), [b[0] for b in blocks]


def nogfp_spec(parent: dict, *, kind: str) -> dict:
    """Derive the NOGFP feature specification from a parent (released or #9) specification.

    ``kind`` is ``"cellprofiler"`` or ``"embedding"``. The parent must declare ``ALL``
    and ``GFP`` channels with ``released_cleaned`` preprocessing. The result keeps the
    parent's model name, so scores report under the parent representation with
    channel ``NOGFP``.
    """
    if kind not in ("cellprofiler", "embedding"):
        raise ValueError("kind must be cellprofiler or embedding")
    if parent.get("preprocessing") != {"kind": "released_cleaned"}:
        raise ValueError("Parent must be a released_cleaned specification")
    channels = parent["channels"]
    all_columns, gfp_columns = channels["ALL"], channels["GFP"]
    if all_columns != parent["features"]:
        raise ValueError("Parent ALL channel must equal the declared feature list")
    selected = nogfp_columns(all_columns)
    removed = [c for c in all_columns if uses_gfp(c)]
    if removed != gfp_columns:
        raise ValueError("ALL minus NOGFP must equal the parent's declared GFP channel exactly")
    if not selected:
        raise ValueError("NOGFP has no features")
    if kind == "embedding":
        prefix, dim, order = embedding_layout(all_columns)
        expected = [f"{prefix}_{ch}_{i}" for ch in order if ch != "gfp" for i in range(dim)]
        if selected != expected or len(selected) != 3 * dim:
            raise ValueError("Embedding NOGFP must be exactly the DNA, AGP and Mito blocks")
        morph = channels.get("Morph")
        if morph is not None and sorted(morph) != sorted(selected):
            raise ValueError("Embedding NOGFP disagrees with the parent's Morph channel")
    else:
        morph = channels.get("Morph")
        if morph is not None and morph != selected:
            raise ValueError("CellProfiler NOGFP disagrees with the parent's Morph (all non-GFP) channel")
    return {"schema_version": 1, "model": parent["model"], "features": selected,
            "channels": {NOGFP_CHANNEL: selected}, "preprocessing": {"kind": "released_cleaned"}}
