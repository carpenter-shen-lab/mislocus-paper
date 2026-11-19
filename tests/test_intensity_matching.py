"""Intensity matching (issue #4, plan 6b): ported method, cell-ID subsetting and opt-in scoring."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl

from prot_loc_benchmark.classification.intensity_matching import (
    INTENSITY_PREFIX,
    IntensityMatcher,
    attach_intensity,
    load_intensity_table,
    match_intensity_multichannel,
)
from prot_loc_benchmark.workflows import evaluations
from prot_loc_benchmark.workflows.evaluations import score_pa, score_xgb

ROOT = Path(__file__).resolve().parents[1]
CASCADE_SINGLE = [(0.25, 0.75), (0.10, 0.90)]
CASCADE_MORPH = [(0.10, 0.90)]


def _make_df(ref_vals, var_vals, col="plate_norm_GFP"):
    n_ref, n_var = len(ref_vals), len(var_vals)
    return pl.DataFrame({
        "Metadata_Plate": ["P1"] * (n_ref + n_var),
        "Metadata_well_position": ["A01"] * n_ref + ["A02"] * n_var,
        "Metadata_ObjectNumber": list(range(n_ref + n_var)),
        "Label": [1] * n_ref + [0] * n_var,
        col: np.concatenate([ref_vals, var_vals]),
    })


class PortedMatchingChecks(unittest.TestCase):
    """The original pipeline's tests, unchanged in substance."""

    def test_single_channel_strict_window_succeeds(self):
        rng = np.random.default_rng(seed=42)
        df = _make_df(rng.normal(0, 1, size=500), rng.normal(0, 1, size=500))
        matched, audit = match_intensity_multichannel(df, ["plate_norm_GFP"], CASCADE_SINGLE)
        self.assertEqual(audit["cascade_step"], 0)
        self.assertEqual(audit["window"], (0.25, 0.75))
        self.assertGreaterEqual(matched.filter(pl.col("Label") == 1).height, 20)
        self.assertGreaterEqual(matched.filter(pl.col("Label") == 0).height, 20)

    def test_single_channel_falls_back_to_permissive(self):
        rng = np.random.default_rng(seed=42)
        df = _make_df(rng.normal(0.0, 1.0, size=500), rng.normal(1.5, 1.0, size=500))
        matched, audit = match_intensity_multichannel(df, ["plate_norm_GFP"], CASCADE_SINGLE)
        self.assertEqual(audit["cascade_step"], 1)
        self.assertEqual(audit["window"], (0.10, 0.90))

    def test_single_channel_returns_none_on_disjoint(self):
        df = _make_df(np.linspace(0.0, 1.0, 500), np.linspace(10.0, 11.0, 500))
        self.assertIsNone(match_intensity_multichannel(df, ["plate_norm_GFP"], CASCADE_SINGLE))

    def test_min_cells_floor_returns_none(self):
        rng = np.random.default_rng(seed=42)
        df = _make_df(rng.normal(0, 1, size=19), rng.normal(0, 1, size=19))
        self.assertIsNone(match_intensity_multichannel(df, ["plate_norm_GFP"], CASCADE_SINGLE, min_cells=20))

    def test_max_ratio_subsamples_larger_group(self):
        rng = np.random.default_rng(seed=42)
        df = _make_df(rng.normal(0, 0.1, size=1000), rng.normal(0, 0.1, size=50))
        matched, _ = match_intensity_multichannel(df, ["plate_norm_GFP"], CASCADE_SINGLE, min_cells=20, max_ratio=3.0)
        self.assertLessEqual(matched.filter(pl.col("Label") == 1).height, 3 * matched.filter(pl.col("Label") == 0).height)

    def test_multichannel_joint_intersection(self):
        rng = np.random.default_rng(seed=42)
        n = 500
        df = pl.DataFrame({"Label": [1] * n + [0] * n, **{c: rng.normal(0, 1, size=2 * n) for c in ["DNA", "AGP", "Mito"]}})
        matched, audit = match_intensity_multichannel(df, ["DNA", "AGP", "Mito"], CASCADE_MORPH)
        self.assertEqual(set(audit["per_col_windows"]), {"DNA", "AGP", "Mito"})
        self.assertTrue(0.3 * 2 * n < matched.height < 2 * n)

    def test_multichannel_empty_overlap_short_circuits(self):
        n = 500
        same = np.concatenate([np.linspace(0, 1, n), np.linspace(0, 1, n)])
        df = pl.DataFrame({"Label": [1] * n + [0] * n, "DNA": same, "AGP": same,
                           "Mito": np.concatenate([np.linspace(0, 1, n), np.linspace(10, 11, n)])})
        self.assertIsNone(match_intensity_multichannel(df, ["DNA", "AGP", "Mito"], CASCADE_MORPH))

    def test_empty_ref_returns_none(self):
        df = pl.DataFrame({"Label": [0] * 100, "plate_norm_GFP": np.linspace(0, 1, 100)})
        self.assertIsNone(match_intensity_multichannel(df, ["plate_norm_GFP"], CASCADE_SINGLE))


class CellSubsetChecks(unittest.TestCase):
    def matcher(self, **kw):
        return IntensityMatcher(mode="gfp", columns=("GFP",), cascade=tuple(CASCADE_SINGLE), **kw)

    def frame(self, ref, var):
        return pl.DataFrame({"cell": list(range(len(ref) + len(var))), "Label": [1] * len(ref) + [0] * len(var),
                             INTENSITY_PREFIX + "GFP": np.concatenate([ref, var])})

    def test_keep_mask_selects_exactly_the_ported_subset_in_row_order(self):
        rng = np.random.default_rng(1)
        for ref, var in [(rng.normal(0, 1, 400), rng.normal(.4, 1, 300)), (rng.normal(0, .1, 900), rng.normal(0, .1, 60))]:
            frame = self.frame(ref, var)
            kept, audit = self.matcher().apply(frame)
            ported, info = match_intensity_multichannel(frame, [INTENSITY_PREFIX + "GFP"], CASCADE_SINGLE)
            self.assertEqual(sorted(kept["cell"].to_list()), sorted(ported["cell"].to_list()))
            self.assertEqual(kept["cell"].to_list(), sorted(kept["cell"].to_list()))
            self.assertEqual((audit["n_ref_kept"], audit["n_var_kept"]), (info["n_ref_after"], info["n_var_after"]))

    def test_missing_intensity_is_never_kept_and_is_counted(self):
        rng = np.random.default_rng(2)
        frame = self.frame(rng.normal(0, 1, 200), rng.normal(0, 1, 200))
        frame = frame.with_columns(pl.when(pl.col("cell") % 7 == 0).then(None).otherwise(pl.col(INTENSITY_PREFIX + "GFP"))
                                   .alias(INTENSITY_PREFIX + "GFP"))
        kept, audit = self.matcher().apply(frame)
        self.assertFalse((kept["cell"] % 7 == 0).any())
        self.assertEqual(audit["n_missing_intensity"], int((frame["cell"] % 7 == 0).sum()))

    def test_size_control_keeps_matched_counts_drawn_at_random(self):
        rng = np.random.default_rng(3)
        frame = self.frame(rng.normal(0, 1, 400), rng.normal(1.0, 1, 300))
        frame = frame.with_columns(pl.when(pl.col("cell") % 11 == 0).then(None).otherwise(pl.col(INTENSITY_PREFIX + "GFP"))
                                   .alias(INTENSITY_PREFIX + "GFP"))
        matched, audit = self.matcher().apply(frame)
        control, control_audit = self.matcher(size_control=True).apply(frame)
        again, _ = self.matcher(size_control=True).apply(frame)
        for label in (1, 0):
            self.assertEqual((control["Label"] == label).sum(), (matched["Label"] == label).sum())
        self.assertEqual((control_audit["n_ref_kept"], control_audit["n_var_kept"]), (audit["n_ref_kept"], audit["n_var_kept"]))
        self.assertTrue(control_audit["size_control"])
        self.assertFalse((control["cell"] % 11 == 0).any())  # only cells eligible for matching
        self.assertNotEqual(sorted(control["cell"].to_list()), sorted(matched["cell"].to_list()))
        self.assertEqual(control["cell"].to_list(), again["cell"].to_list())  # seeded
        size = IntensityMatcher.from_config(ROOT / "configs/rebuttal_b/intensity-matching-size-control.json", "gfp_size")
        self.assertEqual((size.size_control, size.seed, size.cascade), (True, 42, tuple(CASCADE_SINGLE)))

    def test_failed_match_returns_none(self):
        kept, audit = self.matcher().apply(self.frame(np.linspace(0, 1, 100), np.linspace(5, 6, 100)))
        self.assertIsNone(kept)
        self.assertEqual(audit["status"], "match_failed")

    def test_attach_preserves_rows_and_order_and_reports_coverage(self):
        key = dict(Metadata_Plate=["p"] * 4, Metadata_well_position=["A01"] * 4,
                   Metadata_ImageNumber=[1, 1, 2, 2], Metadata_ObjectNumber=[1, 2, 1, 2])
        frame = pl.DataFrame({**key, "f": [1., 2., 3., 4.]}).reverse()
        with tempfile.TemporaryDirectory() as d:
            table = pl.DataFrame({k: v[:3] for k, v in key.items()} | {"Cells_Intensity_MeanIntensity_GFP": [.1, .2, .3]})
            table.write_parquet(Path(d) / "t.parquet")
            joined, coverage = attach_intensity(frame, load_intensity_table(Path(d) / "t.parquet", ["Cells_Intensity_MeanIntensity_GFP"]))
            self.assertEqual(joined["f"].to_list(), frame["f"].to_list())
            self.assertEqual(joined[INTENSITY_PREFIX + "Cells_Intensity_MeanIntensity_GFP"].to_list(), [None, .3, .2, .1])
            self.assertEqual(coverage, {"cells": 4, "cells_with_intensity": 3, "cells_without_intensity": 1})
            pl.concat([table, table.head(1)]).write_parquet(Path(d) / "dup.parquet")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_intensity_table(Path(d) / "dup.parquet", ["Cells_Intensity_MeanIntensity_GFP"])

    def test_declared_config_modes(self):
        config = ROOT / "configs/rebuttal_b/intensity-matching.json"
        gfp = IntensityMatcher.from_config(config, "gfp")
        joint = IntensityMatcher.from_config(config, "4ch")
        self.assertEqual(gfp.columns, ("Cells_Intensity_MeanIntensity_GFP",))
        self.assertEqual(gfp.cascade, ((0.25, 0.75), (0.10, 0.90)))
        self.assertEqual(joint.columns, tuple(f"Cells_Intensity_MeanIntensity_{c}" for c in ["GFP", "DNA", "AGP", "Mito"]))
        self.assertEqual(joint.cascade, ((0.10, 0.90),))
        self.assertEqual((gfp.min_cells, gfp.max_ratio, joint.min_cells, joint.max_ratio), (20, 3.0, 20, 3.0))
        with self.assertRaisesRegex(ValueError, "Undeclared"):
            IntensityMatcher.from_config(config, "dna")


def scoring_frame():
    """Two plates-worth of variant/reference/control wells with an intensity column (from the PA/XGB fixture)."""
    from test_explicit_feature_evaluations import paired_cells
    frame = paired_cells()
    rng = np.random.default_rng(0)
    # Same multiset of intensities in every well: an all-inclusive window keeps every cell.
    values = np.tile(rng.permutation(np.linspace(0, 1, 13)), frame.height // 13)
    return frame.with_columns(pl.Series(INTENSITY_PREFIX + "GFP", values))


class OptInScoringChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.channels = {"EMBED": ["f0", "f1", "f2"]}
        self.keep_all = IntensityMatcher(mode="all", columns=("GFP",), cascade=((0.0, 1.0),), min_cells=1, max_ratio=100.)

    def test_all_inclusive_matching_reproduces_native_xgb(self):
        frame = scoring_frame()
        score_xgb(frame, self.channels, self.directory / "native")
        details = score_xgb(frame, self.channels, self.directory / "matched", matcher=self.keep_all)
        for name in ["scores.parquet", "classifier-metrics.parquet", "predictions.parquet"]:
            self.assertTrue(pl.read_parquet(self.directory / "native" / name).equals(pl.read_parquet(self.directory / "matched" / name)), name)
        self.assertFalse((self.directory / "native" / "intensity-matching.parquet").exists())
        audit = pl.read_parquet(self.directory / "matched" / "intensity-matching.parquet")
        self.assertEqual(set(audit["split"]), {"train", "test"})
        self.assertTrue((audit["status"] == "ok").all())
        self.assertEqual(details["intensity_matching"]["mode"], "all")

    def test_all_inclusive_matching_reproduces_native_pa(self):
        frame = scoring_frame()
        score_pa(frame, self.channels, self.directory / "native", workers=1)
        score_pa(frame, self.channels, self.directory / "matched", workers=1, matcher=self.keep_all)
        for name in ["scores.parquet", "controls.parquet"]:
            a = pl.read_parquet(self.directory / "native" / name)
            b = pl.read_parquet(self.directory / "matched" / name)
            self.assertTrue(a.equals(b.select(a.columns)), name)
        audit = pl.read_parquet(self.directory / "matched" / "intensity-matching.parquet")
        self.assertEqual(set(audit["population"]), {"experimental", "control"})

    def test_trimming_matcher_drops_cells_and_records_failures(self):
        frame = scoring_frame()
        strict = IntensityMatcher(mode="gfp", columns=("GFP",), cascade=((0.25, 0.75),), min_cells=20, max_ratio=3.)
        # 13 cells per well and plate: a 20-cell minimum cannot be met, so every fold is skipped.
        with self.assertRaisesRegex(ValueError, "No supported T4 classifier tasks"):
            score_xgb(frame, self.channels, self.directory / "strict", matcher=strict)

    def test_pa_excludes_variants_left_without_cross_plate_positives(self):
        frame = scoring_frame()
        shifted = (pl.col("Metadata_node_type") == "allele") & ~pl.col("Metadata_Plate").str.ends_with("T4")
        frame = frame.with_columns(pl.when(shifted).then(pl.col(INTENSITY_PREFIX + "GFP") + 10)
                                   .otherwise(pl.col(INTENSITY_PREFIX + "GFP")).alias(INTENSITY_PREFIX + "GFP"))
        audits = []
        with self.assertRaisesRegex(ValueError, "left no variant/reference comparison"):
            evaluations._pa_matched_experimental_frame(frame, ["G_variant"], self.keep_all, audits)
        self.assertEqual([a["status"] for a in audits].count("match_failed"), 3)
        self.assertEqual(audits[-1]["status"], "no_supported_t4_query_after_matching")

    def test_pa_reference_copies_are_allele_specific(self):
        frame = scoring_frame()
        second = frame.filter(pl.col("Metadata_gene_allele") == "G_variant").with_columns(
            Metadata_gene_allele=pl.lit("G_other"), Metadata_well_position=pl.lit("A03"))
        frame = pl.concat([frame, second])
        audits = []
        matched = evaluations._pa_matched_experimental_frame(frame, ["G_variant", "G_other"], self.keep_all, audits)
        for allele in ["G_variant", "G_other"]:
            part = matched.filter(pl.col("Metadata_symbol") == f"G::{allele}")
            self.assertEqual(set(part["Metadata_node_type"]), {"allele", "disease_wt"})
            self.assertEqual(set(part.filter(pl.col("Metadata_node_type") == "allele")["Metadata_gene_allele"]), {allele})
        self.assertEqual(len(audits), 8)


class LauncherAndCliChecks(unittest.TestCase):
    """Settings with an ``intensity_matching`` block add pinned flags to XGB/PA only; the CLI binds them."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def matched_settings(self, mode="all"):
        import hashlib
        from test_reproduction_workflow import fixture
        manifest, settings_path, data = fixture(self.root)
        config = self.root / "matching.json"
        config.write_text(json.dumps({"schema_version": 1, "modes": {mode: {
            "columns": ["Cells_Intensity_MeanIntensity_GFP"], "cascade": [[0.0, 1.0]], "min_cells": 1, "max_ratio": 100.0}}}))
        tables = {}
        for batch in ["batchA", "batchB"]:
            frame = pl.read_parquet(data / f"{batch}.parquet")
            path = data / "intensity" / batch / "intensity.parquet"
            path.parent.mkdir(parents=True)
            frame.select("Metadata_Plate", "Metadata_well_position", "Metadata_ImageNumber", "Metadata_ObjectNumber").with_columns(
                Cells_Intensity_MeanIntensity_GFP=pl.col("Metadata_ObjectNumber") * 0.01 + pl.col("Metadata_ImageNumber") * 0.001).write_parquet(path)
            tables[batch] = {"path": f"intensity/{batch}/intensity.parquet", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        settings = json.loads(settings_path.read_text())
        settings["intensity_matching"] = {"config": str(config), "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                                          "mode": mode, "tables": tables}
        settings_path.write_text(json.dumps(settings))
        return manifest, settings_path, data

    def test_plan_adds_pinned_matching_flags_to_xgb_and_pa_only(self):
        from prot_loc_benchmark.workflows.reproduce import plan_steps
        manifest, settings_path, data = self.matched_settings()
        steps = plan_steps(manifest, settings_path, data, self.root / "out")
        for step in steps:
            flagged = "--intensity-mode" in step["command"]
            self.assertEqual(flagged, step["name"].split("-")[0] in ("xgb", "pa"), step["name"])
        settings = json.loads(settings_path.read_text())
        settings["intensity_matching"]["tables"]["batchA"]["sha256"] = "0" * 64
        settings_path.write_text(json.dumps(settings))
        with self.assertRaisesRegex(ValueError, "Intensity table hash"):
            plan_steps(manifest, settings_path, data, self.root / "out")

    def test_cli_records_matching_and_coverage(self):
        import subprocess
        import sys
        from prot_loc_benchmark.workflows.reproduce import plan_steps
        manifest, settings_path, data = self.matched_settings()
        step, = [s for s in plan_steps(manifest, settings_path, data, self.root / "out") if s["name"] == "xgb-toy-EMBED-batchA"]
        run = subprocess.run(step["command"], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr[-2000:])
        output = Path(step["command"][step["command"].index("--output") + 1])
        details = json.loads((output / "evaluation.json").read_text())["details"]
        self.assertEqual(details["intensity_matching"]["mode"], "all")
        coverage = details["intensity_matching"]["coverage"]
        self.assertEqual(coverage["cells"], coverage["cells_with_intensity"])
        self.assertTrue((output / "intensity-matching.parquet").exists())


if __name__ == "__main__":
    unittest.main()
