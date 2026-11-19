"""DINO baseline registration (issue #9)."""
from prot_loc_benchmark.classification.channels import get_feature_channels
from prot_loc_benchmark.config import BENCHMARK_CHANNELS, REP_FEATURE_FILES, REP_RAW_FILES


def test_dino_registered_for_06_route():
    assert REP_RAW_FILES["dino_vits16"] == "embeddings.parquet"
    assert REP_FEATURE_FILES["dino_vits16"] == "features.parquet"
    assert BENCHMARK_CHANNELS["dino_vits16"] == ["GFP", "ALL"]
    assert REP_RAW_FILES["dino_vitb16"] == "embeddings.parquet"


def test_dino_channels_grouped_like_vit():
    cols = [f"dino_{ch}_{i}" for ch in ("gfp", "dna", "agp", "mito") for i in (0, 7)]
    channels = get_feature_channels(cols, "dino_vits16")
    assert channels["GFP"] == ["dino_gfp_0", "dino_gfp_7"]
    assert channels["Morph"] == [c for c in cols if not c.startswith("dino_gfp")]
    assert channels["ALL"] == cols
    assert set(channels) == {"GFP", "DNA", "AGP", "Mito", "Morph", "ALL"}
