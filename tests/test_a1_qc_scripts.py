"""Tests for released A.1 QC/crop scripts, v2 SubCell entrypoints, paper/paths.py, and topk write guard."""
from __future__ import annotations

import importlib.util
import os
import py_compile
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "analyses/topk"))

import paths as paper_paths  # noqa: E402
from prot_loc_benchmark import config  # noqa: E402
from prot_loc_benchmark.preprocessing import crop as crop_mod  # noqa: E402
from prot_loc_benchmark.preprocessing.image_quality import (  # noqa: E402
    compute_image_quality,
    compute_qc_metrics,
    flag_image,
)


def _load_script_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestA1ScriptsAndConfig(unittest.TestCase):
    def test_scripts_py_compile(self):
        scripts = [
            ROOT / "pipeline/03_site_image_qc.py",
            ROOT / "pipeline/04_select_cells.py",
            ROOT / "pipeline/05_extract_crops.py",
            ROOT / "pipeline/08c_train_subcell_allele_v2.py",
            ROOT / "pipeline/08d_extract_subcell_allele_v2.py",
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            for idx, script in enumerate(scripts):
                self.assertTrue(script.is_file(), f"Missing script: {script}")
                py_compile.compile(str(script), cfile=str(Path(tmpdir) / f"{idx}.pyc"), doraise=True)

    def test_scripts_help_cli(self):
        for rel in (
            "pipeline/03_site_image_qc.py",
            "pipeline/04_select_cells.py",
            "pipeline/05_extract_crops.py",
        ):
            with self.subTest(script=rel):
                res = subprocess.run([sys.executable, str(ROOT / rel), "--help"], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("usage:", res.stdout.lower())

        subcell_py = ROOT / ".pixi/envs/subcell/bin/python"
        py_for_subcell = str(subcell_py) if subcell_py.is_file() else (sys.executable if importlib.util.find_spec("lightning") else None)
        if py_for_subcell is None:
            self.skipTest("subcell environment not installed")
        for rel in (
            "pipeline/08c_train_subcell_allele_v2.py",
            "pipeline/08d_extract_subcell_allele_v2.py",
        ):
            with self.subTest(script=rel):
                res = subprocess.run([py_for_subcell, str(ROOT / rel), "--help"], capture_output=True, text=True)
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("usage:", res.stdout.lower())

    def test_a1_thresholds_and_lazy_cupy_error(self):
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
        if importlib.util.find_spec("cupy") is None:
            with self.assertRaisesRegex(ImportError, "raw-qc"):
                crop_mod.get_gpu_memory_info()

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

    def test_03_plate_scoped_output_dir(self):
        mod03 = _load_script_module("site_qc_03", "pipeline/03_site_image_qc.py")
        batch = "2025_01_27_Batch_13"
        plate = "2025_01_27_B13A7A8P1_T1"
        self.assertEqual(mod03.resolve_site_qc_output_dir(batch, None), config.SITE_QC_DIR / batch)
        self.assertEqual(mod03.resolve_site_qc_output_dir(batch, plate), config.SITE_QC_DIR / batch / "plates" / plate)

    def test_04_fail_closed_missing_site_qc(self):
        mod04 = _load_script_module("select_cells_04", "pipeline/04_select_cells.py")
        df = pl.DataFrame({"Metadata_Plate": ["P1"], "Metadata_Well": ["A01"], "Metadata_Site": [1]})
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with patch.object(mod04, "SITE_QC_DIR", tmp):
                with self.assertRaises(FileNotFoundError):
                    mod04.apply_site_qc_filter(df, "2025_01_27_Batch_13")
                # Missing site_qc_flags.parquet alone must also fail closed
                batch_dir = tmp / "2025_01_27_Batch_13"
                batch_dir.mkdir()
                pl.DataFrame({"plate": ["P1"], "well": ["A01"], "drop_well": [False], "n_sites_flagged": [0], "drop_sites": [[]]}).write_parquet(
                    batch_dir / "well_qc_flags.parquet"
                )
                with self.assertRaises(FileNotFoundError):
                    mod04.apply_site_qc_filter(df, "2025_01_27_Batch_13")
                # Explicit override allows bypass
                out = mod04.apply_site_qc_filter(df, "2025_01_27_Batch_13", allow_missing_site_qc=True)
                self.assertEqual(out.height, 1)

    def test_05_disjoint_allele_partition_and_atomic_write(self):
        mod05 = _load_script_module("extract_crops_05", "pipeline/05_extract_crops.py")
        alleles = [f"GENE{i}_Var{i}" for i in range(25)] + ["ALK", "ALK_Arg1275Gln"]
        parts = [set(mod05.partition_alleles_for_gpu(alleles, g, 4)) for g in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertEqual(parts[i] & parts[j], set())
        self.assertEqual(set().union(*parts), set(alleles))

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            writer = mod05.AsyncCropWriter(out, num_threads=1)
            row = {
                "Metadata_CellID": "C1",
                "Metadata_Plate": "P1",
                "Metadata_Well": "A01",
                "Metadata_Site": 1,
                "Metadata_ImageNumber": 1,
                "Metadata_ObjectNumber": 1,
                "Nuclei_AreaShape_Center_X": 100.0,
                "Nuclei_AreaShape_Center_Y": 100.0,
            }
            data = {ch: [np.zeros((128, 128), dtype=np.uint16)] for ch in mod05.CHANNELS}
            data["metadata_rows"] = [row]
            self.assertFalse(mod05._is_allele_complete(out, "ALK", 1))
            writer._save_allele("ALK", data)
            self.assertTrue(mod05._is_allele_complete(out, "ALK", 1))
            self.assertFalse(mod05._is_allele_complete(out, "ALK", 2))

    def test_paper_paths_ws_and_pooled_resolution(self):
        prev = os.environ.get("MISLOCUS_DATA")
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            os.environ["MISLOCUS_DATA"] = str(root)
            try:
                for model, subdir in (
                    ("cellprofiler", "cellprofiler"),
                    ("subcell_finetuned_vit", "sc-ft-vit"),
                    ("morphem", "morphem"),
                    ("dino_vits16", "dinov3-vits"),
                ):
                    target = root / "features" / subdir / "2025_01_27_Batch_13.parquet"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(b"")
                    resolved = (paper_paths.WS + "data/representations") / model / "2025_01_27_Batch_13" / "features.parquet"
                    self.assertEqual(Path(os.fspath(resolved)), target)

                    pooled_target = root / "features" / subdir / "pooled.parquet"
                    pooled_target.write_bytes(b"")
                    pooled_resolved = (paper_paths.RUN002 + "pooled") / model / "features.parquet"
                    self.assertEqual(Path(os.fspath(pooled_resolved)), pooled_target)

                cp_via_data = (paper_paths.WS + "data") / "representations/cellprofiler" / "2025_01_27_Batch_13" / "features.parquet"
                self.assertEqual(Path(os.fspath(cp_via_data)), root / "features/cellprofiler/2025_01_27_Batch_13.parquet")
            finally:
                if prev is None:
                    os.environ.pop("MISLOCUS_DATA", None)
                else:
                    os.environ["MISLOCUS_DATA"] = prev

    def test_topk_output_write_guard(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            data_dir = Path(tmpdir) / "readonly-data"
            work_dir = Path(tmpdir) / "writable-work"
            with patch.dict(os.environ, {"MISLOCUS_DATA": str(data_dir), "MISLOCUS_WORK": str(work_dir)}):
                sys.modules.pop("topk", None)
                import topk as topk_mod

                self.assertTrue(Path(topk_mod.OUT).resolve().is_relative_to(work_dir.resolve()))
                self.assertTrue(Path(topk_mod.CACHE).resolve().is_relative_to(work_dir.resolve()))
                self.assertFalse(Path(topk_mod.OUT).resolve().is_relative_to(data_dir.resolve()))
                self.assertFalse(Path(topk_mod.CACHE).resolve().is_relative_to(data_dir.resolve()))


if __name__ == "__main__":
    unittest.main()
