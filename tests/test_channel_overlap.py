"""Channel-overlap (issue #21) contracts on small hand-checkable fixtures."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score

from prot_loc_benchmark.benchmark import channel_overlap as co

ROOT = Path(__file__).resolve().parents[1]
# 2x2: both 3, gfp_only 2, all_only 1, neither 4
GFP = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], bool)
ALL = np.array([1, 1, 1, 0, 0, 1, 0, 0, 0, 0], bool)
GENES = np.array(["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"], dtype=object)


class OverlapStats(unittest.TestCase):
    def test_two_by_two_and_agreement(self):
        s = co.overlap_stats(GFP, ALL)
        self.assertEqual((s["n"], s["n_both"], s["n_gfp_only"], s["n_all_only"], s["n_neither"]), (10, 3, 2, 1, 4))
        self.assertAlmostEqual(s["jaccard"], 3 / 6)
        self.assertAlmostEqual(s["kappa"], cohen_kappa_score(GFP, ALL))
        self.assertAlmostEqual(s["all_hits_in_gfp"], 3 / 4)
        self.assertAlmostEqual(s["gfp_hits_in_all"], 3 / 5)
        self.assertAlmostEqual(s["rate_difference"], .1)
        self.assertAlmostEqual(s["mcnemar_p"], binomtest(2, 3, .5).pvalue)
        self.assertEqual(co.mcnemar_exact(0, 0), 1.0)

    def test_spearman_and_validation(self):
        x = np.arange(10.)
        s = co.overlap_stats(GFP, ALL, x, x[::-1])
        self.assertAlmostEqual(s["spearman"], -1)
        with self.assertRaises(ValueError):
            co.overlap_stats(GFP, ALL[:-1])
        with self.assertRaises(ValueError):
            co.overlap_stats(GFP.astype(float) * 2, ALL)
        with self.assertRaises(ValueError):
            co.overlap_stats(GFP, ALL, x, np.r_[x[:-1], np.nan])

    def test_groups(self):
        groups = co.assign_groups(GFP, ALL)
        self.assertEqual([int((groups == g).sum()) for g in co.GROUPS], [3, 2, 1, 4])
        self.assertEqual(groups[3], "gfp_only")
        self.assertEqual(groups[5], "all_only")


class Bootstrap(unittest.TestCase):
    def test_identical_settings_have_degenerate_intervals(self):
        x = np.arange(10.)
        boot = co.overlap_bootstrap(GFP, GFP, GENES, x, x, n_boot=200, seed=1)["intervals"]
        self.assertEqual(boot["kappa"], (1.0, 1.0))
        self.assertEqual(boot["jaccard"], (1.0, 1.0))
        np.testing.assert_allclose(boot["spearman"], (1.0, 1.0))
        self.assertEqual(boot["rate_difference"], (0.0, 0.0))

    def test_gene_resampling_keeps_genes_whole(self):
        # Only gene B mixes calls; every draw's counts are sums of whole genes.
        boot = co.overlap_bootstrap(GFP, ALL, GENES, n_boot=500, seed=2)
        lo, hi = boot["intervals"]["jaccard"]
        self.assertLessEqual(lo, .5)
        self.assertGreaterEqual(hi, .5)
        self.assertTrue(np.all((boot["draws"]["kappa"] <= 1) | np.isnan(boot["draws"]["kappa"])))

    def test_reproducible(self):
        a = co.overlap_bootstrap(GFP, ALL, GENES, n_boot=100, seed=3)["intervals"]
        b = co.overlap_bootstrap(GFP, ALL, GENES, n_boot=100, seed=3)["intervals"]
        self.assertEqual(a, b)


class Enrichment(unittest.TestCase):
    Y = np.array([1, 1, 0, 1, 1, 0, 0, np.nan, 0, 1], float)

    def test_counts_shares_and_labels(self):
        l0 = np.array([1, np.nan, 0, 0, np.nan, 1, 0, 0, np.nan, 0])
        rows = {r["group"]: r for r in co.group_enrichment(GFP, ALL, GENES, self.Y, {"L0": l0}, n_boot=100, n_perm=50)}
        self.assertEqual(set(rows), {*co.GROUPS, *co.HIT_SETS, "all"})
        both = rows["both"]  # alleles 0,1,2: labels 1,1,0
        self.assertEqual((both["n"], both["clinvar_labelled"], both["clinvar_plp"]), (3, 3, 2))
        self.assertAlmostEqual(both["plp_share"], 2 / 3)
        self.assertEqual((both["n_genes"], both["top_gene"]), (2, "A:2"))
        self.assertEqual((both["L0_labelled"], both["L0_positives"]), (2, 1))
        self.assertEqual((rows["all_only"]["L0_positives"], rows["neither"]["clinvar_labelled"]), (1, 3))
        self.assertEqual(rows["all"]["clinvar_labelled"], 9)
        self.assertEqual(rows["gfp_hit"]["n"], 5)
        for row in rows.values():
            if row["group"] != "all" and not np.isnan(row.get("within_perm_p_greater", np.nan)):
                self.assertTrue(0 < row["within_perm_p_greater"] <= 1)

    def test_within_gene_enrichment_detects_member_pathogenic(self):
        # 20 genes, each with one P member (GFP-only) and one B non-member.
        genes = np.repeat([f"G{i}" for i in range(20)], 2)
        gfp = np.tile([True, False], 20)
        y = np.tile([1., 0.], 20)
        rows = {r["group"]: r for r in co.group_enrichment(gfp, np.zeros(40, bool), genes, y, n_boot=100, n_perm=200)}
        self.assertLess(rows["gfp_only"]["within_perm_p_greater"], .01)
        self.assertEqual(rows["gfp_only"]["plp_share"], 1.0)
        self.assertEqual(rows["all_only"]["n"], 0)

    def test_contrast(self):
        genes = np.repeat([f"G{i}" for i in range(12)], 2)
        gfp = np.tile([True, False], 12)
        alls = ~gfp
        y = np.tile([1., 0.], 12)
        c = co.group_contrast(gfp, alls, genes, y, n_boot=200, n_perm=200)
        self.assertEqual((c["gfp_only_plp"], c["gfp_only_labelled"], c["all_only_plp"]), (12, 12, 0))
        self.assertAlmostEqual(c["plp_share_difference"], 1.0)
        self.assertEqual((c["plp_share_difference_lo"], c["plp_share_difference_hi"]), (1.0, 1.0))
        self.assertLess(c["within_perm_p_gfp_only_greater"], .01)
        self.assertGreater(c["within_perm_p_all_only_greater"], .5)
        small = co.group_contrast(GFP, ALL, GENES, self.Y, n_boot=50, n_perm=20)
        self.assertTrue(np.isnan(small["plp_share_difference_lo"]))  # fewer than 5 labelled per group

    def test_label_validation(self):
        with self.assertRaises(ValueError):
            co.group_enrichment(GFP, ALL, GENES, np.full(10, 2.), n_boot=10, n_perm=10)


class Families(unittest.TestCase):
    def test_feature_family(self):
        self.assertEqual(co.feature_family("Cells_Intensity_MeanIntensity_GFP"), {"GFP": 1.0})
        self.assertEqual(co.feature_family("Cells_Correlation_Correlation_DNA_GFP"), {"GFP": 1.0})
        self.assertEqual(co.feature_family("Cells_Correlation_Correlation_AGP_DNA"), {"DNA": .5, "AGP": .5})
        self.assertEqual(co.feature_family("Nuclei_Texture_Contrast_Mito_3_00"), {"Mito": 1.0})
        self.assertEqual(co.feature_family("Cells_AreaShape_Area"), {"shape_other": 1.0})

    def test_intensity_rule(self):
        self.assertTrue(co.is_intensity_feature("Cells_Intensity_MeanIntensity_DNA"))
        self.assertFalse(co.is_intensity_feature("Cells_Intensity_MassDisplacement_DNA"))
        self.assertTrue(co.is_intensity_feature("Nuclei_Location_CenterMassIntensity_X_AGP"))
        self.assertFalse(co.is_intensity_feature("Nuclei_Location_Center_X"))
        self.assertFalse(co.is_intensity_feature("Cells_Texture_SumAverage_GFP_3_00"))

    def test_family_shares(self):
        s = co.family_shares({"Cells_Intensity_MeanIntensity_GFP": 2., "Cells_Intensity_MeanIntensity_DNA": 1.,
                              "Cells_Correlation_Correlation_AGP_Mito": 1.})
        self.assertAlmostEqual(s["GFP"], .5)
        self.assertAlmostEqual(s["DNA"], .25)
        self.assertAlmostEqual(s["AGP"], .125)
        self.assertAlmostEqual(sum(s[f] for f in co.FAMILIES), 1)
        self.assertAlmostEqual(s["GFP_intensity"], .5)
        self.assertAlmostEqual(s["nonGFP_intensity"], .25)
        self.assertTrue(np.isnan(co.family_shares({})["GFP"]))

    def test_group_family_shares(self):
        groups = np.array(["both"] * 4 + ["all_only"] * 4, dtype=object)
        shares = np.c_[np.r_[[.8] * 4, [.2] * 4], np.r_[[.2] * 4, [.8] * 4]]
        genes = np.array([f"G{i}" for i in range(8)], dtype=object)
        rows = co.group_family_shares(groups, shares, genes, ["GFP", "other"], n_boot=200)
        row = next(r for r in rows if r["group"] == "all_only" and r["family"] == "GFP")
        self.assertAlmostEqual(row["mean_share"], .2)
        self.assertAlmostEqual(row["diff_vs_both"], -.6)
        self.assertLessEqual(row["diff_lo"], -.6 + 1e-9)
        with self.assertRaises(ValueError):
            co.group_family_shares(groups, shares[:-1], genes, ["GFP", "other"])


class Script(unittest.TestCase):
    def test_end_to_end(self):
        rng = np.random.default_rng(0)
        alleles = [f"G{i // 3}_v{i}" for i in range(30)]
        rows, clinical = [], []
        for rep in ["cellprofiler", "vit"]:
            for ch in ["GFP", "ALL"]:
                for cohort in ["complete_pair_any", "complete_pair_all"]:
                    for a in alleles:
                        rows.append({"representation": rep, "channel": ch, "allele": a, "cohort": cohort,
                                     "mean_score": rng.random(), "hit": bool(rng.random() < .3), "n_batches": 2})
        summary = pd.DataFrame(rows)
        for a in alleles:
            clinical.append({"allele": a, "predictor": "clinvar", "coarse_label": rng.choice(["Pathogenic", "Benign", "VUS"])})
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            report = tmp / "report"
            report.mkdir()
            summary.to_parquet(report / "allele_summary.parquet")
            pd.DataFrame(clinical).to_parquet(report / "clinical-alleles.parquet")
            (report / "report.json").write_text(json.dumps({"details": {"any_rule": "sidak"}}))
            pd.DataFrame({"allele": alleles, "gene": [a.split("_")[0] for a in alleles],
                          "L0_author": [1.0] + [0.0] * 29, "L1_text_major_change": [np.nan] * 30}).to_csv(
                tmp / "labels.csv", index=False)
            out = tmp / "out"
            subprocess.run([sys.executable, str(ROOT / "analyses/channel_attribution/33_channel_overlap.py"), "--report", "v2", "xgb",
                            str(report), "--labels", str(tmp / "labels.csv"), "--n-boot", "50", "--n-perm", "20",
                            "--extra", "ablation", "vit", "ALL", "--output", str(out)], check=True,
                           env={"PYTHONPATH": str(ROOT / "src"), "CUDA_VISIBLE_DEVICES": "",
                                "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "POLARS_MAX_THREADS": "8"})
            overlap = pd.read_csv(out / "overlap.csv")
            self.assertEqual(len(overlap), 4)
            self.assertEqual(sorted(overlap.rule.unique()), ["sidak", "strict"])
            self.assertTrue((overlap.n == 30).all())
            enrichment = pd.read_csv(out / "enrichment.csv")
            self.assertEqual(len(enrichment), 4 * 7)
            self.assertTrue((out / "summary.md").read_text().startswith("# Protein-channel"))
            self.assertTrue((out / "extra.csv").exists())
            self.assertEqual(len(pd.read_csv(out / "label-positives.csv")), 4)


if __name__ == "__main__":
    unittest.main()
