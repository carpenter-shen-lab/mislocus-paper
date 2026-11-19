"""Issue #35: protocol v2 XGB eligibility combined with plan 6b intensity matching."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import polars as pl

from prot_loc_benchmark.classification.intensity_matching import IntensityMatcher
from prot_loc_benchmark.workflows.evaluations import score_xgb
from test_intensity_matching import scoring_frame

V2 = dict(train_plate_rule='at_least_two_of_three', max_imbalance=5.0, control_eligibility='same_as_variants')


class V2MatchingChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.channels = {"EMBED": ["f0", "f1", "f2"]}
        self.keep_all = IntensityMatcher(mode="all", columns=("GFP",), cascade=((0.0, 1.0),), min_cells=1, max_ratio=100.)

    def test_all_inclusive_matching_reproduces_native_v2_xgb(self):
        frame = scoring_frame()
        native = score_xgb(frame, self.channels, self.directory / "native", **V2)
        matched = score_xgb(frame, self.channels, self.directory / "matched", matcher=self.keep_all, **V2)
        for name in ["scores.parquet", "classifier-metrics.parquet", "controls.parquet", "predictions.parquet"]:
            self.assertTrue(pl.read_parquet(self.directory / "native" / name).equals(pl.read_parquet(self.directory / "matched" / name)), name)
        self.assertEqual(native["eligibility"], matched["eligibility"])
        self.assertEqual(matched["eligibility"]["control_eligibility"], "same_as_variants")
        self.assertEqual(matched["intensity_matching"]["mode"], "all")


if __name__ == "__main__":
    unittest.main()
