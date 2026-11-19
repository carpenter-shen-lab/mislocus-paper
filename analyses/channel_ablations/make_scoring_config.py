#!/usr/bin/env python3
"""Write launcher manifests/settings for issue #4 plans 1 and 2.

Everything numerical is inherited from configs/analysis/settings.json (the named
corrected T4 protocol); only the scored settings change. XGB control-plate policy
is declared before scoring by mirroring each parent representation:

* subcell_frozen_{rybg,rbg,bg}_{vit,mae}: same cells/QC route as subcell_finetuned_* -> complete
* cellprofiler_* variants: same payload as cellprofiler -> the declared Batch 8
  available-control exceptions of cellprofiler GFP/ALL
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
PLANS = {
    "plan1": [["subcell_frozen_rybg_vit", "EMBED"], ["subcell_frozen_rybg_mae", "EMBED"]],
    "plan2": [["cellprofiler_nointensity", "GFP"], ["cellprofiler_nointensity", "ALL"],
              ["cellprofiler_nogfpintensity", "ALL"]],
    # plan 3 is scored as two launcher runs (one per GPU lane); one channel config each.
    **{f"plan3-{ch}": [[f"subcell_frozen_{ch}_{m}", "EMBED"] for m in ("vit", "mae")] for ch in ("bg", "rbg")},
}
PARENT = {"cellprofiler_nointensity": "cellprofiler", "cellprofiler_nogfpintensity": "cellprofiler",
          "subcell_frozen_rybg_vit": "subcell_finetuned_vit", "subcell_frozen_rybg_mae": "subcell_finetuned_mae",
          **{f"subcell_frozen_{ch}_{m}": f"subcell_finetuned_{m}" for ch in ("bg", "rbg") for m in ("vit", "mae")}}


def sha(p: Path) -> str:
    with p.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--plan", choices=sorted(PLANS), required=True)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "configs/rebuttal_b")
    a = ap.parse_args()
    base_inputs = json.loads((ROOT / "configs/analysis/inputs.json").read_text())
    base_settings = json.loads((ROOT / "configs/analysis/settings.json").read_text())
    released = {(f["representation"], f["batch"]): f for f in base_inputs["features"]}
    settings = copy.deepcopy(base_settings)
    settings["settings"] = PLANS[a.plan]
    models = list(dict.fromkeys(m for m, _ in settings["settings"]))
    exceptions = []
    for model, channel in settings["settings"]:
        for e in base_settings["xgb"]["available_control_exceptions"]:
            if e["representation"] == PARENT[model] and e["channel"] in (channel, "EMBED"):
                exceptions.append({"representation": model, "batch": e["batch"], "channel": channel})
    settings["xgb"]["available_control_exceptions"] = exceptions
    settings["issue4"] = {"plan": a.plan, "parent_representation": {m: PARENT[m] for m in models},
                          "control_policy_rule": "mirror the parent representation's declared exceptions"}
    features = []
    for model in models:
        for batch in settings["batches"]:
            spec = Path("configs/rebuttal_b/specs") / model / f"{batch}.json"
            if model.startswith("cellprofiler_"):
                parent = released[("cellprofiler", batch)]
                entry = {k: parent[k] for k in ("path", "sha256", "size", "batch", "rows")}
                payload = a.data_root / entry["path"]
                assert payload.stat().st_size == entry["size"]
            else:
                rel = f"representations/{model}/{batch}/features.parquet"
                payload = a.data_root / rel
                entry = {"path": rel, "sha256": sha(payload), "size": payload.stat().st_size, "batch": batch,
                         "rows": pq.ParquetFile(payload).metadata.num_rows}
            entry.update(representation=model, spec=str(spec), spec_sha256=sha(ROOT / spec))
            features.append(entry)
    manifest = {"schema_version": 1, "repository": base_inputs["repository"], "revision": base_inputs["revision"],
                "features": features, "clinical_annotation": base_inputs["clinical_annotation"],
                "hpa_annotation": base_inputs["hpa_annotation"],
                "issue4_note": "Frozen 4ch payloads are new 06 outputs (not released); CellProfiler variants reuse the "
                               "released cellprofiler payload with a column-selection spec."}
    if a.plan.startswith("plan3"):
        manifest["issue4_note"] = ("Frozen SubCell 2ch (bg) and 3ch (rbg) payloads are new 06 outputs (not released) of the "
                                   "plan 3 exports; same extractor, cells and 06 parameters as frozen 4ch (plan 1).")
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / f"inputs-{a.plan}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (a.output_dir / f"settings-{a.plan}.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps({"features": len(features), "settings": settings["settings"], "exceptions": exceptions}, indent=1))


if __name__ == "__main__":
    main()
