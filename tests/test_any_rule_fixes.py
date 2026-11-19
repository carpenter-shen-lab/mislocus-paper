"""Small-fixture contracts for the pre-declared any-batch rule fixes (issue #6 follow-up)."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import polars as pl
from scipy.stats import chi2, norm

from prot_loc_benchmark.benchmark import any_rule as ar
from prot_loc_benchmark.benchmark import calibration as cal
from prot_loc_benchmark.benchmark.hits import hit_cohorts
from prot_loc_benchmark.classification.metrics import compute_null_threshold
from prot_loc_benchmark.workflows.clinical import benjamini_hochberg
from test_hit_calibration import PAIRS, PLATE, SETTINGS, pa_control, xgb_grid, xgb_score

ROOT = Path(__file__).resolve().parents[1]


def rows_frame(records):
    return pl.DataFrame(records, schema={"representation": pl.String, "channel": pl.String, "cohort": pl.String,
                                         "id": pl.String, "batch": pl.String, "pair_name": pl.String,
                                         "score": pl.Float64, "gate": pl.Boolean, "p_copairs": pl.Float64,
                                         "k": pl.Int64})


def ladder_units(task="xgb", n=10):
    """Controls with scores 0.01..0.10 (XGB) in both batches of one pair, one gene."""
    if task == "xgb":
        frame = pl.DataFrame([dict(representation="r1", channel="GFP", batch=b, auroc=(i + 1) / 100, imbalance_ratio=1.0,
                                   category="NC", pair_id=f"ctrl__G__{PLATE[b]}__A{i:02d}__B{i:02d}")
                              for b in PLATE for i in range(n)])
    else:
        frame = pl.DataFrame([dict(pa_control("r1", b, "G", f"A{i:02d}", (i + 1) / 100), p_value_vs_ref=.5)
                              for b in PLATE for i in range(n)])
    return cal.control_units(frame, task, PAIRS)


class RuleMathChecks(unittest.TestCase):
    def test_sidak_percentiles(self):
        self.assertEqual(ar.sidak_percentile(1), .95)
        self.assertAlmostEqual(ar.sidak_percentile(2), .974679, places=6)
        self.assertAlmostEqual(1 - ar.sidak_percentile(4) ** 4, .05)
        with self.assertRaises(ValueError):
            ar.sidak_percentile(0)

    def test_empirical_p_and_combinations(self):
        units = ladder_units()
        rows = rows_frame([dict(representation="r1", channel="GFP", cohort="c", id="v", batch=b, pair_name="pair",
                                score=s, gate=True, p_copairs=None, k=2)
                           for b, s in zip(PLATE, [.10, .5])])
        p = ar.empirical_p(rows, units).sort("batch")["p_emp"].to_list()
        self.assertEqual(p, [2 / 11, 1 / 11])  # one control >= 0.10; none >= 0.5
        own = rows.with_columns(score=pl.lit(.10))
        self.assertEqual(ar.empirical_p(own, units, leave_self_out=True)["p_emp"].to_list(), [.1, .1])
        with self.assertRaises(ValueError):
            ar.empirical_p(rows, units, leave_self_out=True)  # 0.5 is not a control
        fisher = ar.combined_calls(ar.empirical_p(rows, units), "xgb", "fisher")
        expected = chi2.sf(-2 * (np.log(2 / 11) + np.log(1 / 11)), 4)
        self.assertAlmostEqual(fisher["p_emp_combined"].item(), expected)
        stouffer = ar.combined_calls(ar.empirical_p(rows, units), "xgb", "stouffer")
        self.assertAlmostEqual(stouffer["p_emp_combined"].item(), norm.sf((norm.isf(2 / 11) + norm.isf(1 / 11)) / np.sqrt(2)))
        single = ar.combined_calls(ar.empirical_p(rows.head(1).with_columns(k=pl.lit(1, dtype=pl.Int64)), units), "xgb", "fisher")
        self.assertAlmostEqual(single["p_emp_combined"].item(), 2 / 11)

    def test_benjamini_hochberg_matches_existing_helper(self):
        values = np.random.default_rng(2).uniform(size=37)
        np.testing.assert_allclose(ar.benjamini_hochberg(values), benjamini_hochberg(values.tolist()))

    def test_pa_combined_gate_is_required(self):
        units = ladder_units("pa")
        rows = rows_frame([dict(representation="r1", channel="GFP", cohort="c", id=f"v{j}", batch=b, pair_name="pair",
                                score=.9, gate=True, p_copairs=p, k=2)
                           for j, p in enumerate([.001, .6]) for b in PLATE])
        self.assertEqual(units["p_copairs"].to_list(), [.5] * units.height)  # copairs p carried from controls
        calls = ar.rule_calls(rows, units, "pa", "fisher").sort("id")
        self.assertEqual(calls["hit"].to_list(), [True, False])


class CohortChecks(unittest.TestCase):
    def test_p95_replay_matches_hit_cohorts_and_sidak_is_stricter_only_for_pairs(self):
        rng = np.random.default_rng(5)
        controls = xgb_grid(rng.uniform(.3, .9, 40).tolist(), rng.uniform(.3, .9, 40).tolist())
        units = cal.control_units(controls, "xgb", PAIRS)
        thresholds = {(r, b): compute_null_threshold(controls.filter((pl.col("representation") == r) & (pl.col("batch") == b)))["GFP"]
                      for r, _ in SETTINGS for b in PLATE}
        rows = [xgb_score(r, b, f"G{g}_v{i}", float(rng.uniform(.6, 1)), thresholds[(r, b)])
                for r, _ in SETTINGS for b in PLATE for g in range(5) for i in range(5)]
        rows += [xgb_score(r, "A_Batch_1", "G9_single", .99, thresholds[(r, "A_Batch_1")]) for r, _ in SETTINGS]
        scores = [pl.DataFrame(rows)]
        reference = hit_cohorts(scores, "xgb", SETTINGS, PAIRS)["allele_summary"]
        batch_rows = ar.cohort_batches(scores, "xgb", SETTINGS, PAIRS)
        self.assertEqual(batch_rows.filter(pl.col("id") == "G9_single")["cohort"].to_list(), ["any_available"] * 2)
        replay = ar.rule_calls(batch_rows, units, "xgb", "original").rename({"id": "allele"})
        merged = replay.join(reference, on=["cohort", "representation", "channel", "allele"])
        self.assertEqual(merged.height, reference.filter(pl.col("cohort") != "complete_pair_all").height)
        self.assertTrue((merged["hit"] == merged["hit_right"]).all())
        sidak = ar.rule_calls(batch_rows, units, "xgb", "sidak").rename({"id": "allele"})
        both = sidak.join(replay, on=["cohort", "representation", "channel", "allele"])
        self.assertTrue((~both["hit"] | both["hit_right"]).all())  # Sidak never adds hits
        single = both.filter(pl.col("k") == 1)
        self.assertTrue((single["hit"] == single["hit_right"]).all())  # k=1 keeps p95

    def test_control_validation_and_author_table(self):
        rng = np.random.default_rng(9)
        units = cal.control_units(xgb_grid(rng.uniform(size=60).tolist(), rng.uniform(size=60).tolist(),
                                           genes=("G1", "G2", "G3")), "xgb", PAIRS)
        rates, logo = ar.control_validation(units, "xgb", SETTINGS)
        pooled = rates.filter(pl.col("pair_name") == "pooled")
        self.assertEqual(set(pooled["rule"]), {"original", "sidak", "fisher", "stouffer"})
        self.assertTrue((pooled["n_units"] == 60).all())
        held = logo.filter(pl.col("gene") == "pooled")
        self.assertTrue((held["n_units"] == 60).all())
        by_rule = dict(pooled.filter(pl.col("representation") == "r1").select("rule", "rate").iter_rows())
        self.assertLessEqual(by_rule["sidak"], by_rule["original"])
        alleles = pl.DataFrame(dict(condition=["x"] * 4, cohort=["c"] * 4, representation=["r1"] * 4, channel=["GFP"] * 4,
                                    allele=["P1", "P2", "N1", "U1"], hit=[True, False, True, True]))
        labels = pl.DataFrame(dict(allele=["P1", "P2", "N1", "N2"], label=[1, 1, 0, 0]))
        row = ar.author_label_table(alleles, labels).row(0, named=True)
        self.assertEqual((row["positives_in_cohort"], row["positives_called"], row["negatives_in_cohort"],
                          row["negatives_called"]), (2, 1, 1, 1))
        self.assertEqual(row["precision"], .5)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class AnyRuleCliChecks(unittest.TestCase):
    def test_cli_on_completed_evaluations(self):
        rng = np.random.default_rng(13)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = root / "settings.json"
            settings.write_text(json.dumps({"settings": SETTINGS}))
            labels = root / "labels.csv"
            pl.DataFrame({"allele": ["GENE0_v0", "GENE1_v0", "GENE2_v0"], "L0_author": ["1.0", "0.0", ""]}).write_csv(labels)
            rules = json.loads((ROOT / "configs/analysis/any_rule_fixes.json").read_text())
            rules["inputs"]["author_labels_sha256"] = sha(labels)
            rules["reporting"]["bootstrap"]["n_boot"] = 20
            rules_path = root / "rules.json"
            rules_path.write_text(json.dumps(rules))
            controls = xgb_grid(rng.uniform(.3, .9, 40).tolist(), rng.uniform(.3, .9, 40).tolist())
            for rep, channel in SETTINGS:
                for batch in PLATE:
                    directory = root / "scores" / rep / channel / batch
                    directory.mkdir(parents=True)
                    part = controls.filter((pl.col("representation") == rep) & (pl.col("batch") == batch))
                    part.write_parquet(directory / "controls.parquet")
                    threshold = compute_null_threshold(part)["GFP"]
                    pl.DataFrame([xgb_score(rep, batch, f"GENE{g}_v{i}", float(rng.uniform(.4, 1)), threshold)
                                  for g in range(6) for i in range(4)]).write_parquet(directory / "scores.parquet")
                    (directory / "evaluation.json").write_text(json.dumps({
                        "status": "complete", "task": "xgb", "model": rep, "batches": [batch],
                        "outputs_sha256": {f: sha(directory / f) for f in ["scores.parquet", "controls.parquet"]}}))
            pairs = root / "pairs.json"
            pairs.write_text(json.dumps({k: list(v) for k, v in PAIRS.items()}))
            out = root / "out"
            env = {"CUDA_VISIBLE_DEVICES": "", "POLARS_MAX_THREADS": "2"}
            result = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "analyses/hit_rule/27_any_rule_fixes.py"), "--task", "xgb",
                                     "--scores-root", str(root / "scores"), "--settings", str(settings),
                                     "--biorep-pairs", str(pairs), "--rules", str(rules_path), "--labels", str(labels),
                                     "--output", str(out)], capture_output=True, text=True, timeout=300, env=env)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            calls = pl.read_parquet(out / "calls.parquet")
            self.assertEqual(set(calls["condition"]), {"original", "strict", "matched_5pct", "sidak", "fisher", "stouffer"})
            author = pl.read_csv(out / "author-positives.csv")
            self.assertTrue((author["positives_in_cohort"] <= 1).all())
            self.assertTrue(json.loads((out / "report.json").read_text())["checks"]["p95_any_replay_matches_hit_cohorts"])


if __name__ == "__main__":
    unittest.main()
