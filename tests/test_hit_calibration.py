"""Small-fixture contracts for aggregated-rule control rates and recalibration (issue #6)."""

import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import polars as pl
from scipy.stats import kendalltau

from prot_loc_benchmark.benchmark import calibration as cal
from prot_loc_benchmark.benchmark.hits import hit_cohorts
from prot_loc_benchmark.classification.metrics import compute_null_threshold

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {"pair": ("A_Batch_1", "B_Batch_2")}
SETTINGS = [("r1", "GFP"), ("r2", "GFP")]
PLATE = {"A_Batch_1": "BAR1_P1", "B_Batch_2": "BBR2_P1"}


def xgb_control(rep, batch, gene, wells, auroc, imbalance=1.0):
    return dict(representation=rep, channel="GFP", batch=batch, auroc=auroc, imbalance_ratio=imbalance,
                category="PC" if gene.startswith("ALK") else "NC", pair_id=f"ctrl__{gene}__{PLATE[batch]}__{wells[0]}__{wells[1]}")


def pa_control(rep, batch, gene, well, score, p=.01):
    return dict(representation=rep, channel="GFP", batch=batch, mAP_vs_ref_norm=score, category="NC",
                corrected_p_value_vs_ref=p, pair_id=f"loo__{gene}__{PLATE[batch]}__{well}")


def xgb_grid(scores_a, scores_b, reps=("r1", "r2"), genes=("G1", "G2")):
    """Units u0..un per gene with batch-A/B AUROCs taken in order from the two lists."""
    rows, i = [], 0
    for gene in genes:
        for k in range(len(scores_a) // len(genes)):
            wells = (f"A{k:02d}", f"B{k:02d}")
            for rep in reps:
                rows.append(xgb_control(rep, "A_Batch_1", gene, wells, scores_a[i]))
                rows.append(xgb_control(rep, "B_Batch_2", gene, wells, scores_b[i]))
            i += 1
    return pl.DataFrame(rows)


class ControlUnitChecks(unittest.TestCase):
    def test_units_match_across_pair_batches_and_validate_identities(self):
        frame = pl.DataFrame([xgb_control("r1", "A_Batch_1", "MAPK9", ("K13", "K14"), .6),
                              xgb_control("r1", "B_Batch_2", "MAPK9", ("K13", "K14"), .7),
                              xgb_control("r1", "B_Batch_2", "ALK_Arg1275Gln", ("I09", "I10"), .8, imbalance=4.0)])
        units = cal.control_units(frame, "xgb", PAIRS)
        self.assertEqual(units.filter(pl.col("gene") == "MAPK9")["unit"].unique().to_list(), ["pair|MAPK9|P1|K13+K14"])
        self.assertEqual(units.filter(pl.col("gene") == "ALK")["control_allele"].item(), "ALK_Arg1275Gln")
        self.assertEqual(units.filter(pl.col("gene") == "ALK")["category"].item(), "PC")
        self.assertTrue(units["gate"].all())
        capped = cal.control_units(frame, "xgb", PAIRS, max_imbalance=3.0)
        self.assertEqual(capped.height, 2)
        with self.assertRaisesRegex(ValueError, "Unrecognised"):
            cal.control_units(frame.with_columns(pair_id=pl.lit("ctrl__X__plate__A01__A02")), "xgb", PAIRS)
        with self.assertRaisesRegex(ValueError, "more than one"):
            cal.control_units(pl.concat([frame, frame]), "xgb", PAIRS)
        with self.assertRaisesRegex(ValueError, "outside"):
            cal.control_units(frame.with_columns(batch=pl.lit("C")), "xgb", PAIRS)
        pa = cal.control_units(pl.DataFrame([pa_control("r1", "A_Batch_1", "RHEB", "I15", .2, p=.2),
                                             pa_control("r1", "B_Batch_2", "RHEB", "I15", .3)]), "pa", PAIRS)
        self.assertEqual(pa["unit"].unique().to_list(), ["pair|RHEB|P1|I15"])
        self.assertEqual(pa.sort("batch")["gate"].to_list(), [False, True])

    def test_thresholds_use_native_quantile_methods(self):
        rng = np.random.default_rng(1)
        values = rng.uniform(.3, .9, 37).tolist()
        frame = pl.DataFrame([xgb_control("r1", "A_Batch_1", "G", (f"A{i}", f"B{i}"), v) for i, v in enumerate(values)])
        native = compute_null_threshold(frame.with_columns(channel=pl.lit("GFP")))["GFP"]
        ours = cal.batch_thresholds(cal.control_units(frame, "xgb", PAIRS), "xgb", .95)["threshold"].item()
        self.assertEqual(ours, native)
        pa = pl.DataFrame([pa_control("r1", "A_Batch_1", "G", f"A{i}", v) for i, v in enumerate(values)])
        linear = cal.batch_thresholds(cal.control_units(pa, "pa", PAIRS), "pa", .95)["threshold"].item()
        self.assertAlmostEqual(linear, float(np.quantile(values, .95)))
        with self.assertRaises(ValueError):
            cal.batch_thresholds(cal.control_units(pa, "pa", PAIRS), "pa", 1.5)


class ControlRateChecks(unittest.TestCase):
    def test_any_all_rates_use_complete_shared_units(self):
        # Four units per setting; thresholds .5 in both batches.
        a = [.9, .9, .1, .1]
        b = [.9, .1, .9, .1]
        frame = xgb_grid(a, b)
        # An incomplete unit (batch A only) and a unit missing in r2 must not enter ANY/ALL.
        frame = pl.concat([frame, pl.DataFrame([xgb_control("r1", "A_Batch_1", "G3", ("Z1", "Z2"), .99)]),
                           pl.DataFrame([xgb_control("r1", s, "G4", ("Y1", "Y2"), .99) for s in PLATE])])
        units = cal.control_units(frame, "xgb", PAIRS)
        thresholds = pl.DataFrame([dict(representation=r, channel="GFP", batch=b, threshold=.5)
                                   for r, _ in SETTINGS for b in PLATE])
        rates = cal.control_rates(units, thresholds, SETTINGS)
        get = lambda rep, scope, group="pooled": rates.filter(
            (pl.col("representation") == rep) & (pl.col("scope") == scope) & (pl.col("group") == group)).row(0, named=True)
        self.assertEqual((get("r1", "any")["n_units"], get("r1", "any")["n_hits"]), (4, 3))
        self.assertEqual((get("r1", "all")["n_units"], get("r1", "all")["n_hits"]), (4, 1))
        self.assertEqual(get("r1", "batch", "A_Batch_1")["n_units"], 6)  # native population keeps every unit
        self.assertEqual(get("r1", "batch_complete", "A_Batch_1")["n_units"], 4)
        unshared = cal.control_rates(units, thresholds, SETTINGS, shared=False)
        self.assertEqual(unshared.filter((pl.col("representation") == "r1") & (pl.col("scope") == "any"))["n_units"].item(), 5)
        predicted = cal.independence_prediction(rates).filter(pl.col("representation") == "r1").row(0, named=True)
        self.assertAlmostEqual(predicted["any_independent"], .75)
        self.assertAlmostEqual(predicted["all_independent"], .25)

    def test_pa_gate_blocks_control_hits(self):
        rows = [pa_control("r1", b, "G", "A01", .9, p=.5) for b in PLATE] + \
               [pa_control("r1", b, "G", "A02", .9) for b in PLATE]
        units = cal.control_units(pl.DataFrame(rows), "pa", PAIRS)
        thresholds = pl.DataFrame([dict(representation="r1", channel="GFP", batch=b, threshold=.5) for b in PLATE])
        rates = cal.control_rates(units, thresholds, SETTINGS[:1])
        self.assertEqual(rates.filter(pl.col("scope") == "all")["n_hits"].item(), 1)

    def test_calibration_picks_smallest_admissible_percentile(self):
        rng = np.random.default_rng(7)
        a, b = rng.uniform(size=200).tolist(), rng.uniform(size=200).tolist()
        units = cal.control_units(xgb_grid(a, b, genes=("G1", "G2", "G3", "G4")), "xgb", PAIRS)
        grid = tuple(round(.5 + i * .005, 3) for i in range(101))
        for rule in cal.RULES:
            fitted = cal.calibrate_percentile(units, "xgb", SETTINGS, rule, alpha=.05, grid=grid)
            self.assertEqual(fitted.height, 2)
            for row in fitted.iter_rows(named=True):
                self.assertLessEqual(row["calibration_rate"], .05)
                previous = round(row["q"] - .005, 3)
                if previous >= .5:
                    rates = cal.control_rates(units, cal.batch_thresholds(units, "xgb", previous).drop("q"), SETTINGS)
                    self.assertGreater(rates.filter((pl.col("scope") == rule) & (pl.col("representation") == row["representation"]))["rate"].item(), .05)
            # Independent uniform nulls land near the analytic percentile.
            self.assertLess(abs(fitted["q"][0] - cal.analytic_percentile(rule)), .06)
        self.assertAlmostEqual(cal.analytic_percentile("any"), .974679, places=5)
        self.assertAlmostEqual(cal.analytic_percentile("all"), .776393, places=5)
        # Perfectly concordant batches: ANY needs no correction, ALL is as lenient as ANY.
        same = cal.control_units(xgb_grid(a, a, genes=("G1", "G2", "G3", "G4")), "xgb", PAIRS)
        q_any = cal.calibrate_percentile(same, "xgb", SETTINGS, "any", grid=grid)["q"][0]
        q_all = cal.calibrate_percentile(same, "xgb", SETTINGS, "all", grid=grid)["q"][0]
        self.assertEqual(q_any, q_all)
        # A rate already below alpha at the lowest percentile is flagged.
        gated = cal.control_units(pl.DataFrame([pa_control("r1", b, "G", f"A{i}", float(i), p=.9)
                                                for b in PLATE for i in range(10)]), "pa", PAIRS)
        floor = cal.calibrate_percentile(gated, "pa", SETTINGS[:1], "any", grid=grid)
        self.assertTrue(floor["at_floor"].item())

    def test_leave_one_gene_out_scores_every_complete_unit_once(self):
        rng = np.random.default_rng(3)
        a, b = rng.uniform(size=60).tolist(), rng.uniform(size=60).tolist()
        units = cal.control_units(xgb_grid(a, b, genes=("G1", "G2", "G3")), "xgb", PAIRS)
        folds = cal.leave_one_gene_out(units, "xgb", SETTINGS, "any", grid=tuple(round(.5 + i * .01, 2) for i in range(51)))
        self.assertEqual(folds.height, 6)
        self.assertEqual(folds.group_by("representation").agg(pl.col("n_units").sum())["n_units"].to_list(), [60, 60])


def xgb_score(rep, batch, allele, auroc, threshold=.7):
    return dict(representation=rep, channel="GFP", batch=batch, allele_var=allele, auroc_mean=auroc,
                null_threshold=threshold, is_hit=auroc > threshold, reporting_hit=auroc > threshold)


class VariantChecks(unittest.TestCase):
    def test_rethresholding_reproduces_native_calls_and_changes_with_thresholds(self):
        rows = [xgb_score(rep, b, f"GENE{g}_v{i}", .5 + .1 * ((g + i + j) % 5))
                for rep, _ in SETTINGS for j, b in enumerate(PLATE) for g in range(3) for i in range(3)]
        scores = [pl.DataFrame(rows)]
        native = hit_cohorts(scores, "xgb", SETTINGS, PAIRS, all_rule="all_retained_batches")["denominators"]
        same = pl.DataFrame([dict(representation=r, channel="GFP", batch=b, threshold=.7) for r, _ in SETTINGS for b in PLATE])
        self.assertTrue(cal.recalibrated_cohorts(scores, "xgb", SETTINGS, same, PAIRS)["denominators"].equals(native))
        strict = same.with_columns(threshold=pl.lit(.99))
        self.assertEqual(cal.recalibrated_cohorts(scores, "xgb", SETTINGS, strict, PAIRS)["denominators"]["n_hits"].sum(), 0)
        with self.assertRaisesRegex(ValueError, "no recalibrated threshold"):
            cal.rethreshold_scores(scores, "xgb", same.head(1))

    def test_gene_bootstrap_rates_ranks_and_tau(self):
        rows = []
        for condition, rates in [("base", (.6, .3, .1)), ("other", (.2, .3, .5))]:
            for s, ((rep, ch), rate) in enumerate(zip([("a", "X"), ("b", "X"), ("c", "X")], rates)):
                for g in range(10):
                    for i in range(10):
                        rows.append(dict(condition=condition, cohort="complete_pair_any", representation=rep, channel=ch,
                                         allele=f"G{g}_v{i}", hit=i < round(rate * 10)))
        frame = pl.DataFrame(rows)
        settings = [("a", "X"), ("b", "X"), ("c", "X")]
        comparison = [(("base", "complete_pair_any"), ("other", "complete_pair_any"))]
        out = cal.gene_bootstrap(frame, settings, n_boot=50, seed=1, comparisons=comparison)
        again = cal.gene_bootstrap(frame, settings, n_boot=50, seed=1, comparisons=comparison)
        self.assertTrue(out["hit_rates"].equals(again["hit_rates"]))
        base = out["hit_rates"].filter(pl.col("condition") == "base").sort("rank")
        self.assertEqual(base["representation"].to_list(), ["a", "b", "c"])
        self.assertEqual(base["hit_rate"].to_list(), [.6, .3, .1])
        self.assertEqual(base["p_top1"].to_list(), [1.0, 0.0, 0.0])  # no between-gene variance in this fixture
        self.assertAlmostEqual(base["gap_to_best_other"][0], .3)
        self.assertAlmostEqual(out["ranking"]["tau_b"].item(), kendalltau([.6, .3, .1], [.2, .3, .5]).statistic)
        for x, y in itertools.product([[1, 2, 2, 3], [3, 1, 2, 2]], repeat=2):
            self.assertAlmostEqual(float(cal.kendall_tau_b(np.array(x, float), np.array(y, float))),
                                   kendalltau(x, y).statistic)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CalibrationCliChecks(unittest.TestCase):
    def test_calibrate_and_export_from_completed_evaluations(self):
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = root / "settings.json"
            settings.write_text(json.dumps({"settings": SETTINGS, "all_rule": "all_retained_batches"}))
            pairs = root / "pairs.json"
            pairs.write_text(json.dumps({k: list(v) for k, v in PAIRS.items()}))
            controls = xgb_grid(rng.uniform(.3, .9, 40).tolist(), rng.uniform(.3, .9, 40).tolist())
            for rep, channel in SETTINGS:
                for batch in PLATE:
                    directory = root / "scores" / rep / channel / batch
                    directory.mkdir(parents=True)
                    part = controls.filter((pl.col("representation") == rep) & (pl.col("batch") == batch))
                    threshold = compute_null_threshold(part)["GFP"]
                    part.write_parquet(directory / "controls.parquet")
                    pl.DataFrame([xgb_score(rep, batch, f"GENE{g}_v{i}", float(rng.uniform(.4, 1)), threshold)
                                  for g in range(6) for i in range(4)]).write_parquet(directory / "scores.parquet")
                    (directory / "evaluation.json").write_text(json.dumps({
                        "status": "complete", "task": "xgb", "model": rep, "batches": [batch],
                        "outputs_sha256": {f: sha(directory / f) for f in ["scores.parquet", "controls.parquet"]}}))
            out = root / "calibration"
            command = [sys.executable, "-I", "-B", str(ROOT / "analyses/hit_rule/26_calibrate_hit_rules.py"), "--task", "xgb",
                       "--scores-root", str(root / "scores"), "--settings", str(settings), "--biorep-pairs", str(pairs),
                       "--n-boot", "20", "--max-imbalance-sensitivity", "3", "--output", str(out)]
            result = subprocess.run(command, capture_output=True, text=True, timeout=300)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            receipt = json.loads((out / "report.json").read_text())
            self.assertEqual(receipt["kind"], "hit-rule-calibration")
            calls = pl.read_parquet(out / "calibrated-hits.parquet")
            self.assertEqual(set(calls["condition"]), {"per_batch_p95", "matched_any", "matched_all",
                                                      "imbalance_capped_per_batch_p95", "imbalance_capped_matched_any",
                                                      "imbalance_capped_matched_all", "nc_only_per_batch_p95",
                                                      "nc_only_matched_any", "nc_only_matched_all"})
            export = root / "tables"
            result = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "pipeline/reports/25_export_tables.py"),
                                     "--calibration-report", str(out), "--output", str(export)],
                                    capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((export / "variant-hit-rates.csv").read_bytes(), (out / "variant-hit-rates.csv").read_bytes())
            self.assertTrue((export / "calibration.tex").exists())
            # A clinical export must refuse a calibration report and vice versa.
            result = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "pipeline/reports/25_export_tables.py"),
                                     "--report", str(out), "--output", str(root / "wrong")],
                                    capture_output=True, text=True, timeout=60)
            self.assertNotEqual(result.returncode, 0)
            # Tampered evaluator output is rejected.
            victim = root / "scores" / "r1" / "GFP" / "A_Batch_1" / "controls.parquet"
            controls.head(3).write_parquet(victim)
            result = subprocess.run(command[:-1] + [str(root / "again")], capture_output=True, text=True, timeout=300)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Changed evaluator output", result.stderr)


if __name__ == "__main__":
    unittest.main()
