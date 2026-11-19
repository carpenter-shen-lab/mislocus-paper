"""Rebuttal #36 (sdcK Q3): fixed per-plate intensity scale for frozen SubCell."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from prot_loc_benchmark import config

ROOT = Path(__file__).resolve().parents[1]


def _scales_module():
    spec = importlib.util.spec_from_file_location("compute_plate_scales", ROOT / "analyses/fixed_scale/compute_plate_scales.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("rep", ["subcell_fixedscale_rbg_vit", "subcell_fixedscale_rbg_mae", "subcell_fixedscale_rybg_vit"])
def test_fixedscale_reps_registered_like_frozen(rep):
    assert config.REP_RAW_FILES[rep] == "embeddings.parquet"
    assert config.REP_FEATURE_FILES[rep] == "features.parquet"
    assert config.BENCHMARK_CHANNELS[rep] == ["EMBED"]


def test_inverted_cdf_quantile_matches_numpy():
    m = _scales_module()
    rng = np.random.default_rng(0)
    values = rng.integers(0, 4000, size=50_000).astype(np.uint16)
    hist = np.bincount(values, minlength=65536)
    for q in (0.1, 1.0, 50.0, 99.0, 99.9):
        assert m.inverted_cdf_quantile(hist, q) == int(np.percentile(values, q, method="inverted_cdf"))


def test_reference_sample_is_deterministic_and_order_free():
    m = _scales_module()
    frame = pd.DataFrame({
        "cell_id": [f"b/c{i}" for i in range(40)], "batch_id": "b",
        "Metadata_Plate": ["P1"] * 20 + ["P2"] * 20,
        "Metadata_node_type": (["disease_wt", "allele"] * 20), "base_path": "x", "cell_idx": range(40)})
    a = m.select_reference_cells(frame, 4)
    b = m.select_reference_cells(frame.sample(frac=1, random_state=3), 4)
    assert a.cell_id.tolist() == b.cell_id.tolist()
    assert set(a.Metadata_node_type) == {"disease_wt"}
    assert a.groupby("Metadata_Plate").size().tolist() == [4, 4]


def test_fixed_scale_keeps_geometry_and_maps_reference_range():
    torch = pytest.importorskip("torch")
    from prot_loc_benchmark.preprocessing.subcell import FixedScaleSubCellPreprocessor, SubCellPreprocessor
    rng = np.random.default_rng(1)
    images = torch.from_numpy(rng.integers(100, 3000, size=(2, 3, 128, 128)).astype(np.float32))
    per_cell = SubCellPreprocessor()(images)
    # lo/hi = the joint min/max of the rescaled crop -> same output as joint per-cell min-max (up to its 1e-6 eps)
    base = SubCellPreprocessor()
    import torch.nn.functional as F
    x = F.interpolate(images, size=base.rescaled_size, mode="bilinear", align_corners=False)
    o = base.crop_offset
    x = x[:, :, o:o + base.output_size, o:o + base.output_size]
    lo = x.amin((1, 2, 3))[:, None].expand(2, 3).contiguous()
    hi = x.amax((1, 2, 3))[:, None].expand(2, 3).contiguous()
    fixed, low, high = FixedScaleSubCellPreprocessor()(images, lo, hi)
    assert fixed.shape == per_cell.shape == (2, 3, 448, 448)
    assert torch.allclose(fixed, per_cell, atol=1e-5)
    assert int(low.sum()) == 0 and int(high.sum()) == 0
    # A narrower fixed scale clips, and the same scale gives the same values for every cell (no per-cell rescaling)
    lo2 = torch.full((2, 3), 1000.0)
    hi2 = torch.full((2, 3), 2000.0)
    dim = images.clone()
    dim[1] = images[0] * 0.5
    out, low2, high2 = FixedScaleSubCellPreprocessor()(dim, lo2, hi2)
    assert float(out.min()) == 0.0 and float(out.max()) == 1.0
    assert (low2 > 0).all() and (high2[0] > 0).all()
    assert float(out[1].mean()) < float(out[0].mean())  # dimmer cell stays dimmer
    with pytest.raises(ValueError):
        FixedScaleSubCellPreprocessor()(images, hi2, lo2)


def test_extractor_labels():
    pytest.importorskip("torch")
    pytest.importorskip("models.get_models", reason="needs vendor/subcell_embed on PYTHONPATH")
    from prot_loc_benchmark.representations import subcell_extract as ex
    assert ex.preprocessing_label("rbg") == "AGP,DNA,GFP;128->955->[253:701];joint-minmax-1e-6"
    table = {"low_percent": 0.1, "high_percent": 99.9, "reference": "disease_wt cells of the plate (all splits)",
             "channels_order": ["agp", "mito", "dna", "gfp"],
             "plates": {"P": {"channels": {c: {"lo": i, "hi": 10 + i} for i, c in enumerate(["agp", "mito", "dna", "gfp"])}}}}
    assert ex.preprocessing_label("rbg", "plate-fixed", table) == \
        "AGP,DNA,GFP;128->955->[253:701];plate-fixed-p0.1-p99.9-disease_wt-clip01"
    lo, hi = ex.plate_scale_arrays(table, "rbg")["P"]
    assert lo.tolist() == [0, 2, 3] and hi.tolist() == [10, 12, 13]
