"""Tests for released A.1 QC/crop scripts, v2 training entrypoint, and paper/paths.py WS resolution."""
from __future__ import annotations

import os
import py_compile
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "paper"))

import paths as paper_paths  # noqa: E402
from prot_loc_benchmark import config  # noqa: E402
from prot_loc_benchmark.preprocessing import crop as crop_mod  # noqa: E402
from prot_loc_benchmark.preprocessing.image_quality import (  # noqa: E402
    compute_image_quality,
    compute_qc_metrics,
    flag_image,
)


class TestA1ScriptsAndConfig(unittest.TestCase):
    def test_scripts_py_compile(self):
        scripts = [
            ROOT / "pipeline/03_site_image_qc.py",
            ROOT / "pipeline/04_select_cells.py",
            ROOT / "pipeline/05_extract_crops.py",
            ROOT / "pipeline/08c_train_subcell_allele_v2.py",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, script in enumerate(scripts):
                self.assertTrue(script.is_file(), f"Missing script: {script}")
                py_compile.compile(str(script), cfile=str(Path(tmpdir) / f"{idx}.pyc"), doraise=True)

    def test_a1_thresholds_in_config(self):
        self.assertEqual(config.CROP_SIZE, 128)
        self.assertEqual(config.CROP_HALF, 64)
        self.assertEqual(config.IMAGE_SHAPE, (1080, 1080))
        self.assertEqual(config.QC_MIN_AREA_RATIO, 0.08)
        self.assertEqual(config.QC_MAX_AREA_RATIO, 0.40)
        self.assertEqual(config.QC_MIN_CENTER, 64)
        self.assertEqual(config.QC_MAX_CENTER, 1016)
        self.assertEqual(config.QC_NUM_MAD, 5)
        self.assertEqual(config.QC_MIN_CELLS_PER_ALLELE, 100)
        self.assertEqual(config.SITE_QC_NUM_MAD, 5)
        self.assertEqual(config.SITE_QC_MIN_FLAGGED_METRICS, 2)
        self.assertEqual(config.SITE_QC_WELL_DROP_THRESHOLD, 3)
        self.assertEqual(config.CHANNELS, ["DNA", "GFP", "AGP", "Mito"])
        self.assertEqual(config.TIFF_CHANNEL_MAP, {"DNA": "ch1", "GFP": "ch2", "AGP": "ch3", "Mito": "ch4"})
        self.assertEqual(
            config.SITE_QC_LOW_IS_BAD,
            ["focus_score", "snr", "cv", "fg_bg_ratio", "local_focus_score"],
        )
        self.assertEqual(
            config.SITE_QC_HIGH_IS_BAD,
            ["entropy", "power_log_log_slope", "percent_maximal", "percent_minimal"],
        )
        self.assertEqual(config.SUBCELL_RESCALED_SIZE, 955)
        self.assertIsInstance(crop_mod.HAS_CUPY, bool)

    def test_compute_image_quality_synthetic_uint16(self):
        rng = np.random.default_rng(42)
        y, x = np.mgrid[:128, :128]
        blob = 8000.0 * np.exp(-((x - 64.0) ** 2 + (y - 64.0) ** 2) / (2 * 16.0**2))
        img = np.clip(500.0 + blob + rng.normal(0.0, 25.0, size=(128, 128)), 0, 65535).astype(np.uint16)

        metrics = compute_image_quality(img)
        expected_keys = set(config.SITE_QC_LOW_IS_BAD + config.SITE_QC_HIGH_IS_BAD)
        self.assertEqual(set(metrics), expected_keys)
        for k, v in metrics.items():
            self.assertIsInstance(v, float, k)
            self.assertTrue(np.isfinite(v), k)

        qc5 = compute_qc_metrics(img)
        self.assertEqual(set(qc5), {"focus_score", "snr", "entropy", "cv", "fg_bg_ratio"})
        flags = flag_image(qc5)
        self.assertEqual(set(flags), {"flag_focus", "flag_snr", "flag_entropy", "flagged"})

    def test_paper_paths_ws_resolution(self):
        prev = os.environ.get("MISLOCUS_DATA")
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            os.environ["MISLOCUS_DATA"] = str(root)
            try:
                cp_target = root / "features/cellprofiler/2025_01_27_Batch_13.parquet"
                sc_target = root / "features/sc-ft-vit/2025_01_27_Batch_13.parquet"
                cp_target.parent.mkdir(parents=True, exist_ok=True)
                sc_target.parent.mkdir(parents=True, exist_ok=True)
                cp_target.write_bytes(b"")
                sc_target.write_bytes(b"")

                p_cp = (paper_paths.WS + "data") / "representations/cellprofiler" / "2025_01_27_Batch_13" / "features.parquet"
                p_sc = (paper_paths.WS + "data/representations") / "subcell_finetuned_vit" / "2025_01_27_Batch_13" / "features.parquet"
                self.assertEqual(Path(os.fspath(p_cp)), cp_target)
                self.assertEqual(Path(os.fspath(p_sc)), sc_target)

                for model, subdir in paper_paths.WS_REP_DIRS.items():
                    resolved = paper_paths.resolve(
                        f"{paper_paths.WS_PREFIX}data/representations/{model}/2025_01_27_Batch_13/features.parquet"
                    )
                    self.assertEqual(Path(resolved), root / "features" / subdir / "2025_01_27_Batch_13.parquet")
            finally:
                if prev is None:
                    os.environ.pop("MISLOCUS_DATA", None)
                else:
                    os.environ["MISLOCUS_DATA"] = prev


if __name__ == "__main__":
    unittest.main()
