"""Paired reference/variant cell panels (issue #20): join, display window, seeding."""

import unittest

import numpy as np
import polars as pl

from prot_loc_benchmark.viz import cells as vc


def crop_meta():
    rows = []
    for plate in ["X_P1T3", "X_P1T4"]:
        for image in [10, 11]:
            for obj in [1, 2, 3]:
                rows.append({"Metadata_CellID": f"{plate}_A01_{image}_{obj}", "Metadata_Plate": plate,
                             "Metadata_Well": "A01", "Metadata_Site": 1, "Metadata_ImageNumber": image,
                             "Metadata_ObjectNumber": obj})
    return pl.DataFrame(rows).with_row_index("crop_index")


def predictions(cells):
    return pl.DataFrame([{"Metadata_Plate": p, "Metadata_well_position": w, "Metadata_ImageNumber": i,
                          "Metadata_ObjectNumber": o, "Prediction": 0.5} for p, w, i, o in cells],
                        schema_overrides={"Metadata_ImageNumber": pl.Int32, "Metadata_ObjectNumber": pl.Int32})


class JoinTest(unittest.TestCase):
    def test_exact_join_rate(self):
        meta = crop_meta().filter(pl.col("Metadata_Plate").str.ends_with("T4"))
        test = predictions([("X_P1T4", "A01", 10, 1), ("X_P1T4", "A01", 11, 3), ("X_P1T4", "A01", 12, 1),
                            ("X_P1T3", "A01", 10, 2)])
        joined, rate = vc.join_test_cells(meta, test)
        self.assertEqual(rate, 0.5)  # image 12 has no crop; the T3 cell was filtered out of the crops
        self.assertEqual(sorted(joined["Metadata_CellID"]), ["X_P1T4_A01_10_1", "X_P1T4_A01_11_3"])
        self.assertIn("Prediction", joined.columns)

    def test_full_join(self):
        meta = crop_meta()
        test = predictions([("X_P1T4", "A01", i, o) for i in (10, 11) for o in (1, 2, 3)])
        joined, rate = vc.join_test_cells(meta, test)
        self.assertEqual(rate, 1.0)
        self.assertEqual(joined.height, 6)
        self.assertTrue(joined["Metadata_Plate"].str.ends_with("T4").all())

    def test_well_mismatch_does_not_join(self):
        joined, rate = vc.join_test_cells(crop_meta(), predictions([("X_P1T4", "B02", 10, 1)]))
        self.assertEqual(joined.height, 0)
        self.assertEqual(rate, 0.0)

    def test_duplicate_crop_keys_rejected(self):
        meta = pl.concat([crop_meta(), crop_meta()])
        with self.assertRaises(ValueError):
            vc.join_test_cells(meta, predictions([("X_P1T4", "A01", 10, 1)]))


class WindowTest(unittest.TestCase):
    def test_shared_window_pools_both_sides(self):
        ref = np.zeros((3, 8, 8), np.uint16)
        var = np.full((3, 8, 8), 1000, np.uint16)
        lo, hi = vc.display_window([ref, var])
        pooled = np.concatenate([ref.ravel(), var.ravel()]).astype(float)
        self.assertAlmostEqual(lo, np.percentile(pooled, 1.0))
        self.assertAlmostEqual(hi, np.percentile(pooled, 99.5))
        # The same window is applied to both sides, so their relative brightness is kept.
        self.assertEqual(vc.apply_window(ref, (lo, hi)).max(), 0.0)
        self.assertEqual(vc.apply_window(var, (lo, hi)).min(), 1.0)
        self.assertNotEqual(vc.display_window([ref, var]), vc.display_window([var]))

    def test_window_independent_of_order_and_flat(self):
        rng = np.random.default_rng(0)
        a, b = rng.integers(0, 5000, (2, 4, 16, 16)).astype(np.uint16)
        self.assertEqual(vc.display_window([a, b]), vc.display_window([b, a]))
        lo, hi = vc.display_window(np.full((2, 4, 4), 7, np.uint16))
        self.assertEqual((lo, hi), (7.0, 8.0))

    def test_composite_colours(self):
        crop = {ch: np.full((2, 2), 10.0) for ch in ("dna", "gfp", "agp")}
        windows = {"dna": (0, 10), "gfp": (0, 1e9), "agp": (100, 200)}
        rgb = vc.render_composite(crop, windows)
        np.testing.assert_allclose(rgb[0, 0], [0.0, 1e-8, 1.0], atol=1e-6)


class SeedingTest(unittest.TestCase):
    def cells(self, n=20):
        return pl.DataFrame({"Metadata_CellID": [f"c{i:03d}" for i in range(n)], "crop_index": list(range(n))})

    def test_sample_is_seeded_and_order_independent(self):
        a = vc.sample_cells(self.cells(), 6, 20, "B7", "X_A1", "ref", "A01")
        b = vc.sample_cells(self.cells().reverse(), 6, 20, "B7", "X_A1", "ref", "A01")
        self.assertEqual(a["Metadata_CellID"].to_list(), b["Metadata_CellID"].to_list())
        self.assertEqual(a.height, 6)
        c = vc.sample_cells(self.cells(), 6, 21, "B7", "X_A1", "ref", "A01")
        d = vc.sample_cells(self.cells(), 6, 20, "B8", "X_A1", "ref", "A01")
        self.assertNotEqual(a["Metadata_CellID"].to_list(), c["Metadata_CellID"].to_list())
        self.assertNotEqual(a["Metadata_CellID"].to_list(), d["Metadata_CellID"].to_list())

    def test_small_well_keeps_all(self):
        self.assertEqual(vc.sample_cells(self.cells(4), 6, 20, "x").height, 4)

    def test_derived_seed_stable(self):
        self.assertEqual(vc.derived_seed(20, "a", 1), vc.derived_seed(20, "a", 1))
        self.assertNotEqual(vc.derived_seed(20, "a", 1), vc.derived_seed(20, "a1"))

    def test_select_per_cell_seeded_prefers_new_genes(self):
        table = pl.DataFrame({
            "allele": ["G1_a", "G1_b", "G2_a", "G3_a", "G3_b", "G4_a", "G5_a"],
            "gene": ["G1", "G1", "G2", "G3", "G3", "G4", "G5"],
            "confusion": ["TP", "TP", "TP", "FN", "FN", "FP", "TN"],
        })
        a = vc.select_per_cell(table, 2, 7)
        b = vc.select_per_cell(table.reverse(), 2, 7)
        self.assertTrue(a.equals(b))
        tp = a.filter(pl.col("confusion") == "TP")
        self.assertEqual(tp.height, 2)
        self.assertEqual(tp["gene"].n_unique(), 2)  # G1 and G2, never both G1 alleles
        fn = a.filter(pl.col("confusion") == "FN")
        self.assertEqual(sorted(fn["allele"]), ["G3_a", "G3_b"])  # only one gene available: fill
        self.assertEqual(a.filter(pl.col("confusion") == "FP").height, 1)  # fewer than 2: keep what exists
        self.assertEqual(a.filter(pl.col("confusion") == "TN").height, 1)


if __name__ == "__main__":
    unittest.main()
