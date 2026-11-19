"""Protocol T4 v2 (issue #18): fold rule, eligibility, controls like variants, Sidak hit rule, launcher switches.

Every switch defaults to protocol v1; these tests check both settings.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl

from prot_loc_benchmark.benchmark.hits import control_thresholds, hit_cohorts, sidak_percentile
from prot_loc_benchmark.classification.cv import CVFold, generate_folds, is_t4_fold
from prot_loc_benchmark.workflows.evaluations import score_xgb
from prot_loc_benchmark.workflows.features import validate_frame

ROOT = Path(__file__).resolve().parents[1]


def fold(test, train):
    return CVFold(0, [test], [], list(train), [])


class FoldRule(unittest.TestCase):
    def test_v1_requires_all_three_and_v2_two_of_three(self):
        cases = {  # (test, train) -> (v1, v2)
            ('m_T4', ('m_T1', 'm_T2', 'm_T3')): (True, True),
            ('m_T4', ('m_T1', 'm_T3')): (False, True),
            ('m_T4', ('m_T2', 'm_T3')): (False, True),
            ('m_T4', ('m_T1',)): (False, False),
            ('m_T4', ('m_T1', 'x_T1', 'm_T3')): (False, False),  # a replicate twice
            ('m_T4', ('m_T1', 'm_T2', 'm_T5')): (False, False),
            ('m_T3', ('m_T1', 'm_T2', 'm_T4')): (False, False),
        }
        for (test, train), (v1, v2) in cases.items():
            self.assertEqual(is_t4_fold(fold(test, train)), v1, (test, train))
            self.assertEqual(is_t4_fold(fold(test, train), 'at_least_two_of_three'), v2, (test, train))
        with self.assertRaises(ValueError):
            is_t4_fold(fold('m_T4', ('m_T1', 'm_T2')), 'any')

    def test_two_plate_fold_keeps_its_unfiltered_fold_id(self):
        frame = pl.DataFrame({'Metadata_Plate': ['a_T1', 'a_T3', 'a_T4', 'b_T1', 'b_T2', 'b_T3', 'b_T4'],
                              'Metadata_plate_map_name': ['a'] * 3 + ['b'] * 4,
                              'Metadata_well_position': ['A01'] * 7})
        every = {f.fold_id: f for f in generate_folds(frame, 'single_rep')}
        v1 = generate_folds(frame, 'single_rep', test_split='t4')
        v2 = generate_folds(frame, 'single_rep', test_split='t4', train_plate_rule='at_least_two_of_three')
        self.assertEqual([f.test_plates for f in v1], [['b_T4']])
        self.assertEqual([(f.test_plates, f.train_plates) for f in v2], [(['a_T4'], ['a_T1', 'a_T3']),
                                                                         (['b_T4'], ['b_T1', 'b_T2', 'b_T3'])])
        for f in v2:
            self.assertEqual(every[f.fold_id], f)


def specification():
    return {'schema_version': 1, 'model': 'toy', 'features': ['f0', 'f1', 'f2'],
            'channels': {'EMBED': ['f0', 'f1', 'f2']}, 'preprocessing': {'kind': 'none'}}


def row(plate, well, allele, gene, node, role, index, vector):
    return {'Metadata_Batch': 'toy-batch', 'Metadata_Plate': plate, 'Metadata_well_position': well,
            'Metadata_Site': 1, 'Metadata_ImageNumber': index % 2 + 1, 'Metadata_ObjectNumber': index // 2 + 1,
            'Metadata_gene_allele': allele, 'Metadata_symbol': gene, 'Metadata_node_type': node,
            'Metadata_Control': role, 'Metadata_plate_map_name': 'map',
            **{f'f{i}': float(v) for i, v in enumerate(vector)}}


def cells_without_t2():
    """T1/T3/T4 only. Variant training imbalance 4 (kept at cap 5, dropped at 3).

    Controls: wells A10-A12 (20 cells/plate) and A13 (120 cells/plate); the three
    pairs with A13 have training imbalance 6 and fail the v2 cap.
    """
    rows = []
    for technical in [1, 3, 4]:
        plate = f'map_T{technical}'
        for index in range(20):
            rows.append(row(plate, 'A01', 'G', 'G', 'disease_wt', 'Exp', index, [1, .05, .02]))
            for well in ['A10', 'A11', 'A12']:
                rows.append(row(plate, well, 'CONTROL', 'CONTROL', 'neutral_wt', 'NC', index, [1, 1, 1]))
        for index in range(80):
            rows.append(row(plate, 'A02', 'G_variant', 'G', 'allele', 'Exp', index, [.05, 1, .02]))
        for index in range(120):
            rows.append(row(plate, 'A13', 'CONTROL', 'CONTROL', 'neutral_wt', 'NC', index, [1, 1, 1]))
    return validate_frame(pl.DataFrame(rows), specification())[0]


V2 = dict(train_plate_rule='at_least_two_of_three', max_imbalance=5.0, control_eligibility='same_as_variants')


class EligibilityV2(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_v1_has_no_fold_without_t2(self):
        with patch('prot_loc_benchmark.classification.executor._run_classifier') as fit:
            with self.assertRaisesRegex(ValueError, 'No supported T4 classifier tasks'):
                score_xgb(cells_without_t2(), specification()['channels'], self.directory / 'v1')
            fit.assert_not_called()

    def test_v2_two_plate_folds_cap_five_and_controls_filtered_like_variants(self):
        output = self.directory / 'v2'
        details = score_xgb(cells_without_t2(), specification()['channels'], output, model='toy', **V2)
        metrics = pl.read_parquet(output / 'classifier-metrics.parquet')
        self.assertTrue((metrics['train_plates'] == 'map_T1,map_T3').all())
        self.assertTrue((metrics['test_plates'] == 'map_T4').all())
        variant = metrics.filter(~pl.col('is_control'))
        self.assertEqual(variant['imbalance_ratio'].to_list(), [4.0])
        scores = pl.read_parquet(output / 'scores.parquet')
        self.assertEqual(scores['allele_var'].to_list(), ['G_variant'])  # kept at cap 5 (v1 cap 3 drops it)
        all_controls = metrics.filter(pl.col('is_control'))
        self.assertEqual(all_controls.height, 6)
        controls = pl.read_parquet(output / 'controls.parquet')
        self.assertEqual(controls.height, 3)
        self.assertTrue((controls['imbalance_ratio'] <= 5).all())
        self.assertFalse(controls['pair_id'].str.contains('A13').any())
        excluded = json.loads((output / 'excluded-candidates.json').read_text())
        self.assertEqual(sum('control classifier fails' in e['reason'] for e in excluded), 3)
        self.assertEqual(details['aggregation_maximum_training_imbalance'], 5.0)
        self.assertEqual(details['eligibility'], {'train_plate_rule': 'at_least_two_of_three', 'max_imbalance': 5.0,
                                                  'control_eligibility': 'same_as_variants'})
        self.assertEqual(details['calibration_controls'], 3)

    def test_v2_variant_cap_three_drops_imbalance_four(self):
        output = self.directory / 'cap3'
        with self.assertRaisesRegex(ValueError, 'No variant passes'):
            score_xgb(cells_without_t2(), specification()['channels'], output, model='toy',
                      **{**V2, 'max_imbalance': 3.0})

    def test_v2_refuses_available_control_policy_and_bad_cap(self):
        with self.assertRaisesRegex(ValueError, 'no available-plate policy'):
            score_xgb(cells_without_t2(), specification()['channels'], self.directory / 'x',
                      control_plate_policy='available', **V2)
        with self.assertRaisesRegex(ValueError, 'max_imbalance'):
            score_xgb(cells_without_t2(), specification()['channels'], self.directory / 'y', max_imbalance=float('nan'))


PAIRS = {'first': ('A', 'B'), 'second': ('C', 'D')}


def xgb_controls(rep, batch, values):
    return pl.DataFrame({'representation': rep, 'channel': 'GFP', 'batch': batch, 'auroc': values,
                         'pair_id': [f'ctrl__C_x__P1__w{i}__w{i + 1}' for i in range(len(values))]})


class SidakRule(unittest.TestCase):
    def setUp(self):
        self.values = [i / 100 for i in range(100)]
        self.controls = [xgb_controls('r1', b, self.values) for b in 'ABC']
        self.p95 = control_thresholds(self.controls[0], 'xgb', {1: .95})['threshold_k'][0]
        self.p975 = control_thresholds(self.controls[0], 'xgb', {2: sidak_percentile(2)})['threshold_k'][0]
        self.assertLess(self.p95, self.p975)
        middle = (self.p95 + self.p975) / 2

        def score(batch, allele, value):
            return dict(representation='r1', channel='GFP', batch=batch, allele_var=allele, auroc_mean=value,
                        null_threshold=self.p95)
        self.scores = pl.DataFrame([score('A', 'two', middle), score('B', 'two', .1),
                                    score('C', 'one', middle), score('A', 'high', .999), score('B', 'high', .999)])

    def test_percentiles(self):
        self.assertEqual(sidak_percentile(1), .95)
        self.assertAlmostEqual(sidak_percentile(2), .974679434, places=8)
        with self.assertRaises(ValueError):
            sidak_percentile(0)

    def test_lenient_default_and_sidak_calls(self):
        settings = [('r1', 'GFP')]
        lenient = hit_cohorts(self.scores, 'xgb', settings, PAIRS, all_rule='all_retained_batches')
        sidak = hit_cohorts(self.scores, 'xgb', settings, PAIRS, all_rule='all_retained_batches',
                            any_rule='sidak', controls=self.controls)
        ignored = hit_cohorts(self.scores, 'xgb', settings, PAIRS, all_rule='all_retained_batches', controls=self.controls)
        self.assertTrue(lenient['allele_summary'].equals(ignored['allele_summary']))

        def calls(out):
            return {(r['cohort'], r['allele']): r['hit'] for r in out['allele_summary'].iter_rows(named=True)}
        a, b = calls(lenient), calls(sidak)
        # Two batches, passes p95 but not p97.47 in one: lenient hit, Sidak not.
        self.assertTrue(a['any_available', 'two'])
        self.assertFalse(b['any_available', 'two'])
        self.assertTrue(a['complete_pair_any', 'two'])
        self.assertFalse(b['complete_pair_any', 'two'])
        # One batch: k=1 so the threshold is the p95 under both rules.
        self.assertTrue(a['any_available', 'one'])
        self.assertTrue(b['any_available', 'one'])
        self.assertTrue(b['any_available', 'high'])
        # The strict rule is unchanged.
        for allele in ['two', 'high']:
            self.assertEqual(a['complete_pair_all', allele], b['complete_pair_all', allele])

    def test_sidak_needs_controls_matching_producer_threshold(self):
        settings = [('r1', 'GFP')]
        with self.assertRaisesRegex(ValueError, 'control tables'):
            hit_cohorts(self.scores, 'xgb', settings, PAIRS, any_rule='sidak')
        shifted = [xgb_controls('r1', b, [v * .9 for v in self.values]) for b in 'ABC']
        with self.assertRaisesRegex(ValueError, 'does not reproduce'):
            hit_cohorts(self.scores, 'xgb', settings, PAIRS, any_rule='sidak', controls=shifted)
        with self.assertRaisesRegex(ValueError, 'does not reproduce'):
            hit_cohorts(self.scores, 'xgb', settings, PAIRS, any_rule='sidak', controls=self.controls[:1])

    def test_pa_keeps_bh_gate(self):
        controls = [pl.DataFrame({'representation': 'r1', 'channel': 'GFP', 'batch': b,
                                  'mAP_vs_ref_norm': [i / 50 - 1 for i in range(100)]}) for b in 'AB']
        p95 = control_thresholds(controls[0], 'pa', {1: .95})['threshold_k'][0]
        scores = pl.DataFrame([dict(representation='r1', channel='GFP', batch='A', Metadata_gene_allele=a,
                                    mAP_vs_ref_norm=.99, null_threshold_p95=p95, corrected_p_value_vs_ref=p)
                               for a, p in [('sig', .01), ('nonsig', .2)]])
        out = hit_cohorts(scores, 'pa', [('r1', 'GFP')], PAIRS, any_rule='sidak', controls=controls)
        calls = {r['allele']: r['hit'] for r in out['allele_summary'].filter(pl.col('cohort') == 'any_available').iter_rows(named=True)}
        self.assertEqual(calls, {'sig': True, 'nonsig': False})


class LauncherSwitches(unittest.TestCase):
    def plan(self, settings):
        from prot_loc_benchmark.workflows.reproduce import plan_steps
        return plan_steps(ROOT / 'configs/analysis/inputs.json', settings, Path('/nonexistent-data'), Path('/nonexistent-out'),
                          backend='gpu', gpu_uuid='GPU-x')

    def test_v1_plan_has_no_v2_arguments_and_v2_adds_them(self):
        v1 = {s['name']: s['command'] for s in self.plan(ROOT / 'configs/analysis/settings.json')}
        v2 = {s['name']: s['command'] for s in self.plan(ROOT / 'configs/analysis/settings-v2.json')}
        for name, command in v1.items():
            for flag in ['--train-plate-rule', '--max-imbalance', '--control-eligibility', '--any-rule']:
                self.assertNotIn(flag, command, name)
        self.assertFalse(any(name.startswith(('gene-balanced-', 'gb-')) for name in v1))
        self.assertEqual(set(v1) - set(v2), set())
        xgb = [c for n, c in v2.items() if n.startswith('xgb-')]
        self.assertEqual(len(xgb), 54)
        for command in xgb:
            self.assertEqual(command[command.index('--train-plate-rule') + 1], 'at_least_two_of_three')
            self.assertEqual(command[command.index('--max-imbalance') + 1], '5.0')
            self.assertEqual(command[command.index('--control-eligibility') + 1], 'same_as_variants')
            self.assertEqual(command[command.index('--control-plate-policy') + 1], 'complete')
        for task in ['xgb', 'pa']:
            self.assertEqual(v2['report-' + task][v2['report-' + task].index('--any-rule') + 1], 'sidak')
            self.assertIn('gene-balanced-' + task, v2)
        # Everything that is not a v2 switch is the same command.
        for name, command in v1.items():
            if not name.startswith(('xgb-', 'report-')):
                self.assertEqual(command, v2[name], name)


if __name__ == '__main__':
    unittest.main()
