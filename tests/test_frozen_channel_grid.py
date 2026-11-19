"""Frozen SubCell channel grid (issue #4, plan 3): registrations and channel selection."""
import pytest

from prot_loc_benchmark import config

GRID = [f"subcell_frozen_{ch}_{mt}" for ch in ("bg", "rbg") for mt in ("vit", "mae")]


@pytest.mark.parametrize("rep", GRID)
def test_grid_reps_are_registered_like_frozen_rybg(rep):
    family = rep.rsplit("_", 1)[1]
    reference = f"subcell_frozen_rybg_{family}"
    assert config.REP_RAW_FILES[rep] == config.REP_RAW_FILES[reference] == "embeddings.parquet"
    assert config.REP_FEATURE_FILES[rep] == config.REP_FEATURE_FILES[reference] == "features.parquet"
    assert config.BENCHMARK_CHANNELS[rep] == ["EMBED"]
    assert config.canonical_representation(rep) == rep
    pytest.importorskip("xgboost")  # classification package import; absent from the SubCell env
    from prot_loc_benchmark.classification.channels import get_feature_channels
    columns = [f"SubCell_{i}" for i in range(4)]
    assert get_feature_channels(columns, rep) == {"EMBED": columns}


def test_april_portable_registrations_unchanged():
    # Mapping as on the base branch (rebuttal/b-input-controls, 652051e).
    expected = {"subcell_portable_bg_vit": "features.parquet", "subcell_portable_bg_mae": "embeddings.parquet",
                "subcell_portable_rbg_vit": "features.parquet", "subcell_portable_rbg_mae": "features.parquet",
                "subcell_portable_rybg_vit": "embeddings.parquet", "subcell_portable_rybg_mae": "features.parquet",
                "subcell_frozen_rybg_vit": "features.parquet", "subcell_frozen_rybg_mae": "features.parquet"}
    assert {rep: config.REP_FEATURE_FILES[rep] for rep in expected} == expected


def _extractor():
    pytest.importorskip("torch")
    pytest.importorskip("models.get_models", reason="needs vendor/subcell_embed on PYTHONPATH")
    from prot_loc_benchmark.representations import subcell_extract
    return subcell_extract


def test_channel_selection_follows_subcellportable_order():
    ex = _extractor()
    import torch
    assert ex.channel_indices("rybg") is None
    assert ex.channel_indices("rbg") == [0, 2, 3]
    assert ex.channel_indices("bg") == [2, 3]
    images = torch.arange(2 * 4 * 3 * 3, dtype=torch.float32).reshape(2, 4, 3, 3)
    assert ex.select_channels(images, "rybg") is images  # four-channel path: no selection step
    assert torch.equal(ex.select_channels(images, "rbg"), images[:, [0, 2, 3]])
    assert torch.equal(ex.select_channels(images, "bg"), images[:, [2, 3]])


def test_four_channel_labels_and_config_unchanged():
    ex = _extractor()
    from prot_loc_benchmark.representations.subcell_protocol import model_config, resolved_protocol
    assert ex.preprocessing_label("rybg") == "AGP,Mito,DNA,GFP;128->955->[253:701];joint-minmax-1e-6"
    assert ex.preprocessing_label("rbg") == "AGP,DNA,GFP;128->955->[253:701];joint-minmax-1e-6"
    assert ex.preprocessing_label("bg") == "DNA,GFP;128->955->[253:701];joint-minmax-1e-6"
    for family, key in (("vit", "vit_model"), ("mae", "mae_model")):
        assert model_config(family) == model_config(family, 4)
        assert model_config(family)[key]["args"]["num_channels"] == 4
        assert model_config(family, 2)[key]["args"]["num_channels"] == 2
        assert resolved_protocol(family)["model"] == model_config(family, 4)
    with pytest.raises(ValueError):
        model_config("vit", 5)


@pytest.mark.parametrize("channels,n", [("bg", 2), ("rbg", 3), ("rybg", 4)])
def test_wrapper_patch_embedding_width(channels, n):
    ex = _extractor()
    import torch
    for family in ("vit", "mae"):
        wrapper = ex.InferenceWrapper(family, None, torch.device("cpu"), n)
        weight = wrapper.encoder.embeddings.patch_embeddings.projection.weight
        assert weight.shape[1] == n


def test_plan3_scoring_settings_mirror_finetuned_control_policy():
    import importlib.util
    from pathlib import Path
    pytest.importorskip("pyarrow")
    path = Path(__file__).resolve().parents[1] / "analyses/channel_ablations/make_scoring_config.py"
    spec = importlib.util.spec_from_file_location("make_scoring_config", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.PLANS["plan3-bg"] == [["subcell_frozen_bg_vit", "EMBED"], ["subcell_frozen_bg_mae", "EMBED"]]
    assert module.PLANS["plan3-rbg"] == [["subcell_frozen_rbg_vit", "EMBED"], ["subcell_frozen_rbg_mae", "EMBED"]]
    for rep in GRID:
        assert module.PARENT[rep] == f"subcell_finetuned_{rep.rsplit('_', 1)[1]}"
