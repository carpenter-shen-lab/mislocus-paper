"""Issue #29: context-only (NOGFP) feature selections, specifications and launcher configuration."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from prot_loc_benchmark.classification.nogfp import NOGFP_CHANNEL, embedding_layout, nogfp_spec, uses_gfp
from prot_loc_benchmark.workflows.features import validate_spec

ROOT = Path(__file__).resolve().parents[1]
M = ROOT / "configs/rebuttal_m"
BATCHES = ["2024_01_23_Batch_7", "2024_02_06_Batch_8", "2025_01_27_Batch_13",
           "2025_01_28_Batch_14", "2025_03_17_Batch_15", "2025_03_17_Batch_16"]
EXPECTED_DIM = {"vit": 384, "dino_vits16": 384, "dino_vitb16": 768}


def _cp_parent():
    gfp = ["Cells_Intensity_MeanIntensity_GFP", "Cells_Correlation_Correlation_DNA_GFP",
           "Cells_Correlation_K_GFP_AGP", "Nuclei_Texture_SumAverage_GFP_3_00_256",
           "Cytoplasm_RadialDistribution_FracAtD_GFP_2of4", "Cells_Granularity_3_GFP"]
    other = ["Cells_AreaShape_Area", "Cells_Correlation_Correlation_DNA_Mito", "Nuclei_Intensity_MeanIntensity_DNA",
             "Cells_Texture_Variance_AGP_3_00_256"]
    features = [other[0], gfp[0], gfp[1], other[1], gfp[2], other[2], gfp[3], gfp[4], other[3], gfp[5]]
    morph = [c for c in features if c in other]
    return {"schema_version": 1, "model": "cellprofiler", "features": features,
            "channels": {"GFP": [c for c in features if c in gfp], "Morph": morph, "ALL": features},
            "preprocessing": {"kind": "released_cleaned"}}


def _emb_parent(prefix="ViT", dim=3, order=("gfp", "dna", "agp", "mito")):
    features = [f"{prefix}_{ch}_{i}" for ch in order for i in range(dim)]
    return {"schema_version": 1, "model": "morphem", "features": features,
            "channels": {"GFP": [c for c in features if "_gfp_" in c], "ALL": features},
            "preprocessing": {"kind": "released_cleaned"}}


def test_uses_gfp_is_broad_and_case_insensitive():
    assert uses_gfp("Cells_Correlation_Manders_DNA_GFP") and uses_gfp("Cells_Correlation_K_GFP_AGP")
    assert uses_gfp("ViT_gfp_0") and uses_gfp("dino_gfp_767") and uses_gfp("X_Gfp_y")
    assert not uses_gfp("Cells_Correlation_Correlation_DNA_Mito") and not uses_gfp("ViT_dna_0")


def test_cellprofiler_nogfp_drops_every_gfp_feature_including_cross_channel_pairs():
    spec = nogfp_spec(_cp_parent(), kind="cellprofiler")
    validate_spec(spec)
    assert list(spec["channels"]) == [NOGFP_CHANNEL]
    assert spec["features"] == ["Cells_AreaShape_Area", "Cells_Correlation_Correlation_DNA_Mito",
                                "Nuclei_Intensity_MeanIntensity_DNA", "Cells_Texture_Variance_AGP_3_00_256"]
    assert not any("gfp" in c.lower() for c in spec["features"])


def test_cellprofiler_nogfp_rejects_a_gfp_channel_that_misses_a_gfp_column():
    parent = _cp_parent()
    parent["channels"]["GFP"] = parent["channels"]["GFP"][:-1]
    with pytest.raises(ValueError, match="GFP channel"):
        nogfp_spec(parent, kind="cellprofiler")


def test_embedding_nogfp_is_the_dna_agp_mito_blocks():
    spec = nogfp_spec(_emb_parent(), kind="embedding")
    assert spec["features"] == [f"ViT_{ch}_{i}" for ch in ("dna", "agp", "mito") for i in range(3)]
    assert spec["model"] == "morphem"
    validate_spec(spec)


def test_embedding_layout_rejects_noncontiguous_or_unequal_blocks():
    bad = _emb_parent()
    bad["features"] = bad["channels"]["ALL"] = bad["features"][3:6] + bad["features"][:3] + bad["features"][6:9] \
        + bad["features"][3:4]
    with pytest.raises(ValueError):
        embedding_layout(bad["features"])
    with pytest.raises(ValueError):
        embedding_layout(["ViT_gfp_0", "ViT_dna_0", "ViT_dna_1", "ViT_agp_0", "ViT_mito_0"])
    assert embedding_layout(_emb_parent("dino", 4)["features"]) == ("dino", 4, ["gfp", "dna", "agp", "mito"])


def test_parent_must_be_released_cleaned():
    parent = _emb_parent()
    parent["preprocessing"] = {"kind": "none"}
    with pytest.raises(ValueError, match="released_cleaned"):
        nogfp_spec(parent, kind="embedding")


# --- committed declarations --------------------------------------------------------------------

def _record():
    return json.loads((M / "nogfp-construction.json").read_text())


def test_committed_specs_have_no_gfp_column_and_expected_counts():
    record = _record()
    assert list(record["parents"]) == ["cellprofiler", "vit", "dino_vits16", "dino_vitb16"]
    for rep, parent in record["parents"].items():
        assert list(parent["batches"]) == BATCHES
        if rep == "dino_vitb16":   # left out of the paper; its specs are not part of mislocus-paper
            continue
        for batch, item in parent["batches"].items():
            text = (ROOT / item["spec"]).read_text()
            spec = json.loads(text)
            validate_spec(spec)
            assert "gfp" not in text.replace('"NOGFP"', "").lower()
            assert list(spec["channels"]) == [NOGFP_CHANNEL] and spec["channels"][NOGFP_CHANNEL] == spec["features"]
            counts = item["counts"]
            assert counts["NOGFP"] == len(spec["features"]) == counts["ALL"] - counts["GFP"]
            if rep in EXPECTED_DIM:
                dim = EXPECTED_DIM[rep]
                assert (counts["ALL"], counts["GFP"], counts["NOGFP"]) == (4 * dim, dim, 3 * dim)
                prefix = "ViT" if rep == "vit" else "dino"
                assert spec["features"] == [f"{prefix}_{ch}_{i}" for ch in ("dna", "agp", "mito") for i in range(dim)]
            else:
                assert sum(item["removed_by_family"].values()) == counts["GFP"]
                assert item["removed_by_family"]["Correlation"] == len(item["removed_cross_channel"]) > 0


def test_released_parents_regenerate_identically():
    """CellProfiler and MorphEm parents are in this tree: re-derive and compare byte for byte."""
    import hashlib
    record = _record()
    for rep in ("cellprofiler", "vit"):
        for batch, item in record["parents"][rep]["batches"].items():
            parent_text = (ROOT / item["parent_spec"]).read_bytes()
            assert hashlib.sha256(parent_text).hexdigest() == item["parent_spec_sha256"]
            parent = json.loads(parent_text)
            kind = "cellprofiler" if rep == "cellprofiler" else "embedding"
            derived = json.dumps(nogfp_spec(parent, kind=kind), indent=2) + "\n"
            assert derived == (ROOT / item["spec"]).read_text()
            assert hashlib.sha256(derived.encode()).hexdigest() == item["spec_sha256"]
            gfp = [c for c in parent["channels"]["ALL"] if c not in json.loads(derived)["features"]]
            assert gfp == parent["channels"]["GFP"]


def test_manifest_reuses_parent_payloads_so_cells_align_with_all():
    record = _record()
    inputs = json.loads((M / "inputs-nogfp.json").read_text())
    released = {(e["representation"], e["batch"]): e for e in json.loads((ROOT / "configs/analysis/inputs.json").read_text())["features"]}
    entries = {(e["representation"], e["batch"]): e for e in inputs["features"]}
    assert len(entries) == len(inputs["features"]) == 24
    for (rep, batch), entry in entries.items():
        item = record["parents"][rep]["batches"][batch]
        assert {k: entry[k] for k in ("path", "sha256", "size", "rows")} == item["payload"]
        assert entry["spec"] == item["spec"] and entry["spec_sha256"] == item["spec_sha256"]
        if rep in ("cellprofiler", "vit"):
            parent = released[rep, batch]
            assert {k: entry[k] for k in ("sha256", "size", "rows")} == {k: parent[k] for k in ("sha256", "size", "rows")}


def test_settings_inherit_protocol_v2_except_the_scored_settings():
    v2 = json.loads((ROOT / "configs/analysis/settings-v2.json").read_text())
    s = json.loads((M / "settings-nogfp.json").read_text())
    inputs = json.loads((M / "inputs-nogfp.json").read_text())
    assert s["settings"] == [["cellprofiler", "NOGFP"], ["vit", "NOGFP"], ["dino_vits16", "NOGFP"], ["dino_vitb16", "NOGFP"]]
    assert s["dataset_revision"] == inputs["revision"]
    assert {k: v for k, v in s.items() if k not in ("settings", "issue29", "dataset_revision")} == {
        k: v for k, v in v2.items() if k not in ("settings", "dataset_revision")
    }


def test_launcher_plans_24_xgb_and_24_pa_jobs(tmp_path):
    from prot_loc_benchmark.workflows.reproduce import plan_steps
    steps = plan_steps(M / "inputs-nogfp.json", M / "settings-nogfp.json", tmp_path, tmp_path / "out",
                       backend="gpu", gpu_uuid="GPU-x", workers=2)
    names = [s["name"] for s in steps]
    assert sum(n.startswith("xgb-") for n in names) == 24 and sum(n.startswith("pa-") for n in names) == 24
    assert {n for n in names if n.startswith("hpa-") and not n.startswith("hpa-plot")} == {
        "hpa-cellprofiler", "hpa-vit", "hpa-dino_vits16", "hpa-dino_vitb16"}
    xgb = [s for s in steps if s["name"].startswith("xgb-")][0]["command"]
    assert xgb[xgb.index("--channels") + 1] == "NOGFP" and "--train-plate-rule" in xgb


@pytest.mark.skipif(not os.environ.get("MISLOCUS_NOGFP_DATA_ROOT"), reason="needs the issue-29 scoring data root")
def test_payload_schemas_match_declarations():
    """Data-gated: every NOGFP column is in the payload; the payload's GFP columns are exactly ALL minus NOGFP."""
    import pyarrow.parquet as pq
    data_root = Path(os.environ["MISLOCUS_NOGFP_DATA_ROOT"])
    for rep, parent in _record()["parents"].items():
        for batch, item in parent["batches"].items():
            path = data_root / item["payload"]["path"]
            assert path.stat().st_size == item["payload"]["size"]
            metadata = pq.ParquetFile(path).metadata
            assert metadata.num_rows == item["payload"]["rows"]
            names = [c for c in metadata.schema.names if not c.startswith("Metadata_")]
            spec = json.loads((ROOT / item["spec"]).read_text())
            assert set(spec["features"]) <= set(names)
            assert len(names) == item["counts"]["ALL"]
            assert [c for c in names if c not in spec["features"] and "gfp" not in c.lower()] == []
