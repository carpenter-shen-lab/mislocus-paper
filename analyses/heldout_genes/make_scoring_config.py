#!/usr/bin/env python3
"""Write launcher manifests/settings for the issue #3 scorings under protocol T4 v2.

Everything numerical is inherited from configs/analysis/settings-v2.json (protocol
T4 v2, issue #18); only the scored settings change. v2 has no control-plate
exceptions, so none are added. Feature payloads are new 06 outputs under
--data-root/representations/<rep>/<batch>/features.parquet with specs in
configs/rebuttal_a/specs/<rep>/<batch>.json.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]


def sha(p: Path) -> str:
    with p.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--name", required=True, help="output suffix: configs/rebuttal_a/{inputs,settings}-<name>.json")
    ap.add_argument("--reps", nargs="+", required=True, help="representations")
    ap.add_argument("--channel", default="EMBED", help="scored channel (EMBED for SubCell, combined for Cytoself)")
    a = ap.parse_args()
    base_inputs = json.loads((ROOT / "configs/analysis/inputs.json").read_text())
    base = json.loads((ROOT / "configs/analysis/settings-v2.json").read_text())
    if base["protocol"] != "t4-v2" or base["xgb"]["available_control_exceptions"]:
        raise ValueError("Expected protocol t4-v2 without control exceptions")
    settings = copy.deepcopy(base)
    settings["settings"] = [[rep, a.channel] for rep in a.reps]
    settings["issue3"] = {"name": a.name, "base": "configs/analysis/settings-v2.json",
                          "base_sha256": sha(ROOT / "configs/analysis/settings-v2.json"),
                          "note": "only the scored settings differ from protocol T4 v2"}
    features = []
    for rep in a.reps:
        for batch in settings["batches"]:
            rel = f"representations/{rep}/{batch}/features.parquet"
            payload = a.data_root / rel
            spec = Path("configs/rebuttal_a/specs") / rep / f"{batch}.json"
            features.append({"path": rel, "sha256": sha(payload), "size": payload.stat().st_size, "batch": batch,
                             "rows": pq.ParquetFile(payload).metadata.num_rows, "representation": rep,
                             "spec": str(spec), "spec_sha256": sha(ROOT / spec)})
    manifest = {"schema_version": 1, "repository": base_inputs["repository"], "revision": base_inputs["revision"],
                "features": features, "clinical_annotation": base_inputs["clinical_annotation"],
                "hpa_annotation": base_inputs["hpa_annotation"],
                "issue3_note": "payloads are rebuttal 06 outputs (not released); see evidence/issue-3"}
    out = ROOT / "configs/rebuttal_a"
    (out / f"inputs-{a.name}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (out / f"settings-{a.name}.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(json.dumps({"features": len(features), "settings": settings["settings"]}, indent=1))


if __name__ == "__main__":
    main()
