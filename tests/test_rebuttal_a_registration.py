"""Representation registrations used by rebuttal #3 (frozen rybg from PR #12, held-out ViT/MAE/2ch ViT, seed-band ViTs and MAEs) and #33 (fine-tuned ViT channel grid)."""
from prot_loc_benchmark import config
from prot_loc_benchmark.classification.channels import get_feature_channels


def test_new_subcell_reps_are_registered_like_finetuned():
    for rep in ("subcell_frozen_rybg_vit", "subcell_frozen_rybg_mae", "subcell_holdout_v1_vit",
                "subcell_finetuned_vit_s43", "subcell_finetuned_vit_s44", "subcell_holdout_v1_mae",
                "subcell_holdout_v1_bg_vit", "subcell_finetuned_mae_s43", "subcell_finetuned_mae_s44",
                "subcell_holdout_v1_rbg_vit", "subcell_finetuned_bg_vit_s42", "subcell_finetuned_rbg_vit_s42"):
        assert config.REP_RAW_FILES[rep] == config.REP_RAW_FILES["subcell_finetuned_vit"] == "embeddings.parquet"
        assert config.REP_FEATURE_FILES[rep] == config.REP_FEATURE_FILES["subcell_finetuned_vit"] == "features.parquet"
        assert config.BENCHMARK_CHANNELS[rep] == ["EMBED"]
        assert config.canonical_representation(rep) == rep
        columns = [f"SubCell_{i}" for i in range(4)]
        assert get_feature_channels(columns, rep) == {"EMBED": columns}


def test_cytoself_variants_are_registered_like_cytoself():
    for rep in config.CYTOSELF_VARIANT_REPS:
        assert config.REP_RAW_FILES[rep] == config.REP_RAW_FILES["cytoself"] == "latent_codes.parquet"
        assert config.REP_FEATURE_FILES[rep] == config.REP_FEATURE_FILES["cytoself"] == "features.parquet"
        assert config.BENCHMARK_CHANNELS[rep] == config.BENCHMARK_CHANNELS["cytoself"] == ["combined"]
        columns = ["Cytoself_global_0", "Cytoself_global_1", "Cytoself_spectrum_0"]
        assert get_feature_channels(columns, rep) == get_feature_channels(columns, "cytoself")


def test_existing_registrations_unchanged():
    assert config.REP_FEATURE_FILES["subcell_portable_rybg_mae"] == "features.parquet"
    assert config.REP_FEATURE_FILES["subcell_portable_rybg_vit"] == "embeddings.parquet"
    assert config.REP_FEATURE_FILES["subcell_finetuned_vit"] == "features.parquet"
