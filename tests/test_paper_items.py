"""Issue #28: paper table/figure builders (CPU only, synthetic inputs)."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
os.environ.setdefault('MPLBACKEND', 'Agg')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'paper/items'))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import build_manuscript as M  # noqa: E402
import paper_figures as F  # noqa: E402
import paper_tables as T  # noqa: E402
import registry as R  # noqa: E402


def synthetic_frames(settings):
    """Minimal report frames (the columns the builders read) for the given settings."""
    hr, bs, bal, ctrl, within, labels = [], [], [], [], [], []
    for i, s in enumerate(settings):
        k = dict(representation=s.representation, channel=s.channel)
        for cohort, n, hits in [('any_available', 980, 100 + i), ('complete_pair_all', 892, 50 + i), ('complete_pair_any', 892, 90 + i)]:
            hr.append({**k, 'cohort': cohort, 'n_alleles': n, 'n_hits': hits, 'hit_fraction': hits / n})
        within_cohort_map = {
            'any_available': 'ANY_available',
            'complete_pair_any': 'ANY_complete_pair',
            'complete_pair_all': 'ALL_every_retained_batch',
        }
        for cohort in ['any_available', 'complete_pair_any', 'complete_pair_all']:
            for pred in ['clinvar', 'alphamissense', 'esm1b', 'revel', 'mutpred']:
                bs.append({**k, 'task': 'xgb', 'predictor': pred, 'cohort': cohort, 'labelled_alleles': 450, 'TP': 40 + i, 'FP': 10,
                           'precision': (40 + i) / (50 + i), 'F1': .5, 'fisher_p': 1e-4, 'fisher_q': 2e-4})
                within.append({**k, 'task': 'xgb', 'predictor': pred, 'tier': 'coarse',
                               'cohort': within_cohort_map[cohort],
                               'within_TP_perm_p': .001, 'within_TP_perm_q': .002, 'informative_genes': 30,
                               'stratified_AUROC': .7, 'stratified_AUROC_perm_q': .001})
        for pop in ['ANY_available', 'ALL_every_retained_batch']:
            for w in ['pooled', 'gene_macro', 'balanced_k1']:
                bal.append({**k, 'task': 'xgb', 'metric': 'hit_rate', 'population': pop, 'weighting': w, 'estimate': .2,
                            'gene_boot_lo': .1, 'gene_boot_hi': .3, 'draw_lo': .15, 'draw_hi': .25, 'rank': i + 1})
        for pop in ['any_available', 'complete_pair']:
            for w in ['pooled', 'gene_macro']:
                bal.append({**k, 'task': 'xgb', 'metric': 'xgb_AUROC_mean', 'population': pop, 'weighting': w, 'estimate': .8,
                            'gene_boot_lo': .7, 'gene_boot_hi': .85, 'draw_lo': None, 'draw_hi': None, 'rank': i + 1})
        for rule in ['sidak', 'strict']:
            ctrl.append({**k, 'task': 'xgb', 'rule': rule, 'pair_name': 'pooled', 'n_units': 167, 'n_hits': 7, 'rate': 7 / 167})
        labels.append({**k, 'task': 'xgb', 'cohort': 'any_available', 'tier': 'L0_author', 'TP': 8, 'n_pos': 9, 'precision': .3,
                       'AUROC': .9, 'AUROC_lo': .8, 'AUROC_hi': .97, 'positive_hits': 'A_1;B_2'})
    return {'xgb/hit-rate-table': pd.DataFrame(hr), 'xgb/binary-statistics': pd.DataFrame(bs), 'balanced': pd.DataFrame(bal),
            'control': pd.DataFrame(ctrl), 'within': pd.DataFrame(within), 'labels': pd.DataFrame(labels)}


class FormattingTest(unittest.TestCase):
    def test_p_values(self):
        self.assertEqual(T.fmt_p(0.0123), '0.012')
        self.assertEqual(T.fmt_p(1.4e-4), '$1.4\\times10^{-4}$')
        self.assertEqual(T.fmt_p(1e-12), '$<10^{-8}$')
        self.assertEqual(T.fmt_p(float('nan')), '--')

    def test_ci_percent(self):
        self.assertEqual(T.fmt_ci_pct(.315, .253, .385), '32 [25--38]')
        self.assertEqual(T.fmt_ci_pct(.3, float('nan'), .4), '--')


class Table1Test(unittest.TestCase):
    def setUp(self):
        self.settings = [R.BY_KEY[('subcell_finetuned_vit', 'EMBED')], R.BY_KEY[('cellprofiler', 'GFP')], R.BY_KEY[('cell_count', 'SITE')]]
        self.f = synthetic_frames(self.settings)

    def test_frame_values_and_missing_task(self):
        t = T.table1_frame(self.f, self.settings)
        self.assertEqual(list(t.setting), ['SC ft/ViT', 'CellProfiler GFP', 'Cell count (site)'])
        self.assertAlmostEqual(t.loc[0, 'xgb_hit_rate'], 100 / 980)
        self.assertEqual(t.loc[1, 'xgb_L0_pos_called'], 8)
        self.assertFalse(t.loc[0, 'pa_available'])  # no PA frames given

    def test_tex_groups_and_dashes(self):
        t = T.table1_frame(self.f, self.settings)
        a, b = T.table1a_tex(t), T.table1b_tex(t)
        self.assertIn('\\textit{Adapted', a)
        self.assertIn('\\textit{Trivial baselines}', a)
        self.assertIn('8/9', a)
        self.assertEqual(a.count('\\begin{tabular}'), 1)
        self.assertTrue(a.rstrip().endswith('\\endgroup'))
        self.assertIn('& -- & -- & -- & --', b)  # PA columns absent
        for line in a.splitlines():
            if line.startswith('SC ft/ViT'):
                self.assertEqual(line.count('&'), 14)

    def test_duplicate_rows_rejected(self):
        f = dict(self.f)
        f['xgb/hit-rate-table'] = pd.concat([f['xgb/hit-rate-table'], f['xgb/hit-rate-table'].iloc[:1]])
        with self.assertRaises(ValueError):
            T.table1_frame(f, self.settings)

    def test_strict_and_predictors(self):
        s = T.strict_frame(self.f, self.settings)
        self.assertAlmostEqual(s.loc[0, 'xgb_hit_rate'], 50 / 892)
        p = T.predictor_frame(self.f, settings=self.settings)
        self.assertEqual(len(p), 3 * 4)
        tex = T.predictor_tex(p, 'xgb')
        self.assertIn('AlphaMissense', tex)
        self.assertIn('within $p_\\text{BH}$', tex)


class HpaBootstrapTest(unittest.TestCase):
    def test_point_estimate_and_ci(self):
        rng = np.random.default_rng(1)
        genes = [f'G{i}' for i in range(12)]
        locs = ['A_x', 'B_y', 'C_z']
        q = pd.DataFrame([{'Metadata_symbol': g, 'Metadata_hpa_locations': loc, 'normalized_average_precision': rng.normal(.1, .1)}
                          for g in genes for loc in locs if rng.random() < .8])
        disp = pd.DataFrame({'hpa_location': locs, 'display_mAP_hpa_norm': [
            max(0, q[q.Metadata_hpa_locations == loc].normalized_average_precision.mean()) for loc in locs]})
        out = F.hpa_bootstrap({('r', 'c'): q}, {('r', 'c'): disp}, n_boot=200, seed=0)
        point, lo, hi = out[('r', 'c')]
        self.assertAlmostEqual(point, disp.display_mAP_hpa_norm.mean())
        self.assertLessEqual(lo, hi)
        again = F.hpa_bootstrap({('r', 'c'): q}, {('r', 'c'): disp}, n_boot=200, seed=0)
        self.assertEqual(out, again)


class ControlShapBootstrapTest(unittest.TestCase):
    def test_bootstrap_mean_and_interval(self):
        import control_shap as S
        matrix = np.array([[1., 0.], [3., 0.], [2., 1.]])
        est, lo, hi = S.bootstrap(matrix, n_boot=500, seed=42)
        np.testing.assert_allclose(est, [2., 1 / 3])
        self.assertTrue(np.all(lo <= est) and np.all(est <= hi))
        again = S.bootstrap(matrix, n_boot=500, seed=42)
        np.testing.assert_array_equal(lo, again[1])


class NewFigureSmokeTest(unittest.TestCase):
    def test_lacoste_violins_and_gain_shares(self):
        import matplotlib.pyplot as plt
        settings = [R.BY_KEY[('subcell_finetuned_vit', 'EMBED')], R.BY_KEY[('cellprofiler', 'GFP')]]
        rng = np.random.default_rng(0)
        rows, stats = [], []
        for s in settings:
            for label, n in [('Mislocalized', 3), ('Not mislocalized', 7)]:
                rows += [{'representation': s.representation, 'channel': s.channel, 'allele': f'{label}{i}', 'label': label,
                          'score': float(rng.uniform(.5, 1))} for i in range(n)]
            stats.append({'representation': s.representation, 'channel': s.channel, 'n_pos': 3, 'n_neg': 7, 'MWU_q': .01, 'AUROC': .8})
        fig = F.lacoste(pd.DataFrame(rows), settings, pd.DataFrame(stats), 'xgb')
        plt.close(fig)
        overlap = pd.DataFrame([{'task': t, 'pair': p, 'n': 100, 'n_both': 10, 'n_gfp_only': 5, 'n_all_only': 5}
                                for t in ['xgb', 'pa'] for p in ['cellprofiler', 'vit']])
        enrichment = pd.DataFrame([{'task': t, 'pair': p, 'group': g, 'clinvar_labelled': 10, 'plp_share': .7, 'plp_share_lo': .6,
                                    'plp_share_hi': .8} for t in ['xgb', 'pa'] for p in ['cellprofiler', 'vit']
                                   for g in ['both', 'gfp_only', 'all_only', 'neither']])
        shares = pd.DataFrame([{'group': g, 'family': f, 'mean_share': .25, 'n': 10} for g in ['both', 'gfp_only', 'all_only', 'neither']
                               for f in ['GFP', 'DNA', 'AGP', 'Mito']])
        fig = F.channel_attribution(overlap, enrichment, shares)
        self.assertEqual(len(fig.axes), 3)
        plt.close(fig)


class RegistryTest(unittest.TestCase):
    def test_keys_unique_and_groups(self):
        self.assertEqual(len(R.BY_KEY), len(R.ALL_SETTINGS))
        self.assertEqual(len(R.SETTINGS), len(R.ALL_SETTINGS) - len(R.EXCLUDED_SETTINGS))
        self.assertEqual(len(R.ORIGINAL), 9)
        self.assertTrue(set(R.PAPER_ORDER) == {s.key for s in R.ORIGINAL})
        self.assertTrue({s.group for s in R.SETTINGS} <= set(R.GROUPS))
        self.assertTrue(all(s.representation in F.FAMILY for s in R.SETTINGS))
        self.assertNotIn(('intensity_only', 'GFP'), {s.key for s in R.hpa_settings()})


class ManuscriptTest(unittest.TestCase):
    def test_replace_requires_exactly_one_match(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'x.tex'
            p.write_text('a b a')
            with self.assertRaises(ValueError):
                M.replace(p, 'a', 'c')
            M.replace(p, 'b', 'c')
            self.assertEqual(p.read_text(), 'a c a')

    def test_table_float_same_number(self):
        text = M.table_float('tab:x', 'cap', 'body\n', same_number=True)
        self.assertIn('\\addtocounter{table}{-1}', text)
        self.assertLess(text.index('addtocounter'), text.index('\\caption'))
        self.assertIn('\\label{tab:x}', text)


if __name__ == '__main__':
    unittest.main()
