#!/usr/bin/env python3
"""Write intensity-free CellProfiler specifications (issue #4, plan 2).

Derives column selections from the released CellProfiler specifications only;
the released feature payloads are referenced unchanged (no rewriting, no
re-normalization). Outputs:

* ``<out>/specs/cellprofiler_nointensity/<batch>.json``   variant (a): GFP, ALL
* ``<out>/specs/cellprofiler_nogfpintensity/<batch>.json`` variant (b): ALL
  (variant (b) GFP is identical to variant (a) GFP by construction and is not duplicated)
* ``<out>/cellprofiler_intensity_families.json``: rule, per-batch counts and dropped columns
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from prot_loc_benchmark.classification.feature_families import (
    KEPT_INTENSITY_MEASURES, feature_family, is_gfp, is_intensity_magnitude, variant_channels,
)

BATCHES = ["2024_01_23_Batch_7", "2024_02_06_Batch_8", "2025_01_27_Batch_13",
           "2025_01_28_Batch_14", "2025_03_17_Batch_15", "2025_03_17_Batch_16"]
VARIANTS = {
    "cellprofiler_nointensity": dict(gfp_only=False, channels=["GFP", "ALL"],
                                     description="(a) no intensity-magnitude features in any channel"),
    "cellprofiler_nogfpintensity": dict(gfp_only=True, channels=["ALL"],
                                        description="(b) GFP intensity-magnitude features removed only"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--released-specs", type=Path, default=Path("configs/analysis/specs/cellprofiler"))
    ap.add_argument("--output", type=Path, default=Path("configs/rebuttal_b"))
    a = ap.parse_args()
    record = {
        "issue": "the analysis repository#4 plan 2",
        "rule": {
            "dropped": "<Compartment>_Intensity_<Measure>_* except Measure in "
                       f"{sorted(KEPT_INTENSITY_MEASURES)}; <Compartment>_Location_*Intensity*",
            "kept": "Correlation, RadialDistribution (FracAtD/MeanFrac/RadialCV), Texture, Granularity, "
                    "AreaShape, ObjectSkeleton, Intensity_MassDisplacement",
            "variant_a": VARIANTS["cellprofiler_nointensity"]["description"],
            "variant_b": VARIANTS["cellprofiler_nogfpintensity"]["description"],
            "note": "Variant (b) GFP == variant (a) GFP by construction; scored once as cellprofiler_nointensity/GFP.",
            "limitation": "Texture SumAverage/SumVariance/Contrast/Variance still co-vary with brightness; kept per the declared rule.",
            "source": "configs/analysis/specs/cellprofiler/<batch>.json (released, unchanged)",
        },
        "batches": {},
    }
    for batch in BATCHES:
        src = a.released_specs / f"{batch}.json"
        released = json.loads(src.read_text())
        assert released["model"] == "cellprofiler" and released["preprocessing"] == {"kind": "released_cleaned"}
        dropped = [c for c in released["features"] if is_intensity_magnitude(c)]
        entry = {
            "released_spec_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "released_counts": {k: len(released["channels"][k]) for k in ("GFP", "ALL")},
            "dropped_all_channels": dropped,
            "dropped_gfp": [c for c in dropped if is_gfp(c)],
            "dropped_by_family": {},
            "variants": {},
        }
        for c in dropped:
            key = f"{feature_family(c)}_{c.split('_')[2]}"
            entry["dropped_by_family"][key] = entry["dropped_by_family"].get(key, 0) + 1
        for model, v in VARIANTS.items():
            channels = variant_channels(released["channels"], v["channels"], gfp_only=v["gfp_only"])
            features = [c for c in released["features"] if any(c in cols for cols in channels.values())]
            spec = {"schema_version": 1, "model": model, "features": features, "channels": channels,
                    "preprocessing": {"kind": "released_cleaned"}}
            path = a.output / "specs" / model / f"{batch}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(spec, indent=2) + "\n"
            path.write_text(text)
            entry["variants"][model] = {"counts": {k: len(c) for k, c in channels.items()},
                                        "spec": str(path), "spec_sha256": hashlib.sha256(text.encode()).hexdigest()}
        record["batches"][batch] = entry
        print(batch, entry["released_counts"], {m: e["counts"] for m, e in entry["variants"].items()})
    (a.output / "cellprofiler_intensity_families.json").write_text(json.dumps(record, indent=1) + "\n")


if __name__ == "__main__":
    main()
