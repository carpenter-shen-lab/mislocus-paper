"""Matched-channel frozen SubCell registrations (issue #4, plan 1)."""
from prot_loc_benchmark import config
from prot_loc_benchmark.classification.channels import get_feature_channels


def test_frozen_rybg_reps_are_registered_like_finetuned():
    for family in ("vit", "mae"):
        rep = f"subcell_frozen_rybg_{family}"
        finetuned = f"subcell_finetuned_{family}"
        assert config.REP_RAW_FILES[rep] == config.REP_RAW_FILES[finetuned] == "embeddings.parquet"
        assert config.REP_FEATURE_FILES[rep] == config.REP_FEATURE_FILES[finetuned] == "features.parquet"
        assert config.BENCHMARK_CHANNELS[rep] == ["EMBED"]
        assert config.canonical_representation(rep) == rep
        columns = [f"SubCell_{i}" for i in range(4)]
        assert get_feature_channels(columns, rep) == {"EMBED": columns}


def test_existing_registrations_unchanged():
    # The older April-extractor names keep their previous file mapping.
    assert config.REP_FEATURE_FILES["subcell_portable_rybg_mae"] == "features.parquet"
    assert config.REP_FEATURE_FILES["subcell_portable_rybg_vit"] == "embeddings.parquet"
    assert config.REP_FEATURE_FILES["subcell_finetuned_vit"] == "features.parquet"
    assert config.BENCHMARK_CHANNELS["cellprofiler"] == ["DNA", "Mito", "AGP", "GFP", "Morph", "ALL"]
