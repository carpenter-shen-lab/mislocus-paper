"""CellProfiler feature families for intensity-free input controls (issue #4, plan 2).

Pure column selection over already-cleaned released features: nothing here
reads, rewrites or re-normalizes feature values. The rule is declared, not tuned:

* **intensity magnitude** (dropped): every ``<Compartment>_Intensity_<Measure>_...``
  feature except ``MassDisplacement`` (Mean/Median/Integrated/Min/Max/quartile,
  Std/MAD and all ``*Edge`` variants carry the absolute stain scale), and every
  ``<Compartment>_Location_*Intensity*`` feature (intensity-weighted positions).
* everything else is kept: Correlation, RadialDistribution (FracAtD, MeanFrac,
  RadialCV), Texture, Granularity, AreaShape, ObjectSkeleton and
  ``Intensity_MassDisplacement``.

Known limitation (stated, not corrected): some Haralick texture statistics
(e.g. SumAverage, SumVariance, Contrast, Variance) are computed on rescaled grey
levels and still co-vary with stain brightness. The declared rule keeps texture.
"""
from __future__ import annotations

GFP_TOKEN = "_GFP"
KEPT_INTENSITY_MEASURES = frozenset({"MassDisplacement"})


def feature_family(name: str) -> str:
    """Return the CellProfiler measurement family (second ``_`` token)."""
    parts = name.split("_")
    if len(parts) < 3:
        raise ValueError(f"Not a CellProfiler feature name: {name!r}")
    return parts[1]


def is_intensity_magnitude(name: str) -> bool:
    parts = name.split("_")
    family = feature_family(name)
    if family == "Intensity":
        return parts[2] not in KEPT_INTENSITY_MEASURES
    if family == "Location":
        return "Intensity" in parts[2]
    return False


def is_gfp(name: str) -> bool:
    return GFP_TOKEN in name


def drop_intensity(columns: list[str], *, gfp_only: bool) -> list[str]:
    """Remove intensity-magnitude features, preserving the declared column order.

    ``gfp_only=False`` is variant (a): no intensity-magnitude features in any channel.
    ``gfp_only=True`` is variant (b): only GFP intensity-magnitude features removed.
    """
    return [c for c in columns if not (is_intensity_magnitude(c) and (is_gfp(c) or not gfp_only))]


def variant_channels(channels: dict[str, list[str]], names: list[str], *, gfp_only: bool) -> dict[str, list[str]]:
    """Derive variant channel lists from a released specification's channel mapping."""
    out = {}
    for name in names:
        selected = drop_intensity(channels[name], gfp_only=gfp_only)
        if not selected:
            raise ValueError(f"Channel {name!r} has no features left")
        out[name] = selected
    return out
