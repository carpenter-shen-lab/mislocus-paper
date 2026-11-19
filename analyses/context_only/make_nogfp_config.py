#!/usr/bin/env python3
"""Declare the issue #29 context-only (NOGFP) settings: specifications, construction record, launcher config.

For each parent representation the NOGFP specification is derived from the parent's
ALL specification by ``prot_loc_benchmark.classification.nogfp.nogfp_spec`` (column
selection only). The payload is the parent's payload, unchanged, so NOGFP scores the
same cells as ALL.

Parents (``--parent REP KIND MANIFEST ROOT``):

* ``cellprofiler``, ``vit`` (MorphEm): ``configs/analysis/inputs.json``, released specs.
* ``dino_vits16``, ``dino_vitb16``: #9's ``configs/rebuttal_g/inputs-dino{,_b}.json`` and
  specs (PR #27). ``ROOT`` is a checkout of that branch.

Outputs, under ``--output-dir`` (default ``configs/rebuttal_m``):

* ``specs/<parent spec dir>/<batch>.json``: one channel, ``NOGFP``.
* ``nogfp-construction.json``: parent spec/payload hashes and per-batch counts
  (ALL, GFP, NOGFP; for CellProfiler the removed GFP features by family).
* ``inputs-nogfp.json`` and ``settings-nogfp.json``: launcher manifest and settings.
  Everything numerical is inherited from ``configs/analysis/settings-v2.json``
  (protocol T4 v2); only the scored settings change.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from prot_loc_benchmark.classification.nogfp import NOGFP_CHANNEL, nogfp_spec, uses_gfp  # noqa: E402

ORDER = ["cellprofiler", "vit", "dino_vits16", "dino_vitb16"]


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parent", nargs=4, action="append", required=True, metavar=("REP", "KIND", "MANIFEST", "ROOT"))
    ap.add_argument("--parent-label", action="append", default=[], metavar="REP=TEXT",
                    help="provenance text for a parent (e.g. branch and commit)")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "configs/rebuttal_m")
    a = ap.parse_args()
    labels = dict(x.split("=", 1) for x in a.parent_label)
    base_inputs = json.loads((ROOT / "configs/analysis/inputs.json").read_text())
    settings_path = ROOT / "configs/analysis/settings-v2.json"
    base_settings = json.loads(settings_path.read_text())
    batches = base_settings["batches"]
    parents = {rep: (kind, Path(manifest), Path(root)) for rep, kind, manifest, root in a.parent}
    if list(parents) != ORDER:
        raise SystemExit(f"declare parents in the order {ORDER}")
    record = {
        "issue": "the analysis repository#29",
        "rule": {
            "nogfp": "ALL minus every feature whose name contains 'gfp' (case-insensitive); checked equal to ALL minus the "
                     "parent's declared GFP channel; embeddings additionally checked to be exactly the DNA, AGP and Mito "
                     "CLS blocks",
            "values": "column selection on the parent's released_cleaned payload; no rewriting or re-normalization; "
                      "the cells are the parent's (ALL) cells",
            "preprocessing_equivalence": "see src/prot_loc_benchmark/classification/nogfp.py: CellProfiler decorrelation is "
                                         "GFP-aware (non-GFP pass independent of GFP features) and every other 06 step is "
                                         "per feature or per cell; embedding decorrelation removed nothing from ALL, so it "
                                         "removes nothing from the NOGFP subset",
        },
        "parents": {},
    }
    features, settings_list = [], []
    for rep in ORDER:
        kind, manifest_path, parent_root = parents[rep]
        manifest = json.loads(manifest_path.read_text())
        if manifest["revision"] != base_settings["dataset_revision"]:
            raise SystemExit(f"{rep}: parent manifest revision differs from settings-v2")
        entries = {(e["representation"], e["batch"]): e for e in manifest["features"]}
        record["parents"][rep] = {"kind": kind, "manifest": str(manifest_path), "provenance": labels.get(rep, ""),
                                  "manifest_sha256": sha_bytes(manifest_path.read_bytes()), "batches": {}}
        for batch in batches:
            entry = entries[rep, batch]
            parent_spec_path = parent_root / entry["spec"]
            raw = parent_spec_path.read_bytes()
            if sha_bytes(raw) != entry["spec_sha256"]:
                raise SystemExit(f"{rep} {batch}: parent spec hash differs from its manifest")
            parent = json.loads(raw)
            spec = nogfp_spec(parent, kind=kind)
            spec_rel = Path("configs/rebuttal_m/specs") / Path(entry["spec"]).parent.name / f"{batch}.json"
            out = a.output_dir / "specs" / Path(entry["spec"]).parent.name / f"{batch}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(spec, indent=2) + "\n"
            out.write_text(text)
            removed = [c for c in parent["channels"]["ALL"] if uses_gfp(c)]
            item = {
                "parent_spec": entry["spec"], "parent_spec_sha256": entry["spec_sha256"],
                "payload": {k: entry[k] for k in ("path", "sha256", "size", "rows")},
                "counts": {"ALL": len(parent["channels"]["ALL"]), "GFP": len(parent["channels"]["GFP"]),
                           NOGFP_CHANNEL: len(spec["features"])},
                "spec": str(spec_rel), "spec_sha256": sha_bytes(text.encode()),
            }
            if kind == "cellprofiler":
                item["removed_by_family"] = dict(sorted(Counter(c.split("_")[1] for c in removed).items()))
                item["removed_cross_channel"] = sorted(
                    c for c in removed if any(ch in c.split("_") for ch in ("DNA", "AGP", "Mito")))
            assert item["counts"]["ALL"] == item["counts"]["GFP"] + item["counts"][NOGFP_CHANNEL]
            record["parents"][rep]["batches"][batch] = item
            features.append({**{k: entry[k] for k in ("path", "sha256", "size", "batch", "rows")},
                             "representation": rep, "spec": str(spec_rel), "spec_sha256": item["spec_sha256"]})
        settings_list.append([rep, NOGFP_CHANNEL])
    settings = copy.deepcopy(base_settings)
    settings["settings"] = settings_list
    assert settings["xgb"]["available_control_exceptions"] == []
    settings["issue29"] = {"plan": "nogfp", "parent_protocol": "configs/analysis/settings-v2.json (T4 v2, #18)",
                           "sha256_parent_settings": sha_bytes(settings_path.read_bytes()),
                           "construction": "configs/rebuttal_m/nogfp-construction.json"}
    inputs = {"schema_version": 1, "repository": base_inputs["repository"], "revision": base_inputs["revision"],
              "features": features, "clinical_annotation": base_inputs["clinical_annotation"],
              "hpa_annotation": base_inputs["hpa_annotation"],
              "issue29_note": "NOGFP reuses each parent's payload unchanged (released CellProfiler/MorphEm; #9 06-processed "
                              "DINOv3) with a column-selection spec; payloads are hard links under the issue-29 scoring "
                              "data root."}
    a.output_dir.mkdir(parents=True, exist_ok=True)
    (a.output_dir / "nogfp-construction.json").write_text(json.dumps(record, indent=1) + "\n")
    (a.output_dir / "inputs-nogfp.json").write_text(json.dumps(inputs, indent=2) + "\n")
    (a.output_dir / "settings-nogfp.json").write_text(json.dumps(settings, indent=2) + "\n")
    for rep in ORDER:
        print(rep, {b: v["counts"] for b, v in record["parents"][rep]["batches"].items()})


if __name__ == "__main__":
    main()
