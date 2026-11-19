#!/usr/bin/env python3
"""Write launcher manifests/settings for the issue #9 (rebuttal G) baselines.

Everything numerical is inherited from ``configs/analysis/settings-v2.json``
(protocol T4 v2, issue #18); only the scored settings change. Under v2 the controls
are filtered like the variants and admit no available-plate exceptions, so none are
declared. Payloads are new narrow files under the scoring data root, so their hashes
and row counts are pinned here. Specs live in ``configs/rebuttal_g/specs``.

Plans:
* ``baselines``: intensity_only GFP/Morph/ALL and cell_count SITE.
* ``dino``: dino_vits16 GFP/ALL. The GFP setting is the dino_gfp_* column subset of the same payload.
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
    "baselines": [["intensity_only", "GFP"], ["intensity_only", "Morph"], ["intensity_only", "ALL"],
                  ["cell_count", "SITE"]],
    "dino": [["dino_vits16", "GFP"], ["dino_vits16", "ALL"]],
    "dino_b": [["dino_vitb16", "GFP"], ["dino_vitb16", "ALL"]],
}


def sha(p: Path) -> str:
    with p.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--plan", choices=sorted(PLANS), required=True)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "configs/rebuttal_g")
    a = ap.parse_args()
    base_inputs = json.loads((ROOT / "configs/analysis/inputs.json").read_text())
    base_settings = json.loads((ROOT / "configs/analysis/settings-v2.json").read_text())
    settings = copy.deepcopy(base_settings)
    settings["settings"] = PLANS[a.plan]
    assert settings["xgb"]["available_control_exceptions"] == []
    settings["issue9"] = {"plan": a.plan, "parent_protocol": "configs/analysis/settings-v2.json (T4 v2, #18)",
                          "sha256_parent_settings": sha(ROOT / "configs/analysis/settings-v2.json")}
    features = []
    for model in dict.fromkeys(m for m, _ in settings["settings"]):
        for batch in settings["batches"]:
            rel = f"representations/{model}/{batch}/features.parquet"
            payload = a.data_root / rel
            spec = Path("configs/rebuttal_g/specs") / model / f"{batch}.json"
            features.append({"path": rel, "sha256": sha(payload), "size": payload.stat().st_size, "batch": batch,
                             "rows": pq.ParquetFile(payload).metadata.num_rows, "representation": model,
                             "spec": str(spec), "spec_sha256": sha(ROOT / spec)})
    manifest = {"schema_version": 1, "repository": base_inputs["repository"], "revision": base_inputs["revision"],
                "features": features, "clinical_annotation": base_inputs["clinical_annotation"],
                "hpa_annotation": base_inputs["hpa_annotation"],
                "issue9_note": "New narrow payloads (released CellProfiler metadata + baseline columns, or 06-processed "
                               "DINO embeddings) under the issue-9 scoring data root; not part of the release."}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / f"inputs-{a.plan}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (a.output_dir / f"settings-{a.plan}.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps({"features": len(features), "settings": settings["settings"]}, indent=1))


if __name__ == "__main__":
    main()
