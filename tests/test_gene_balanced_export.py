"""Gene-balanced main-table assembly and the shared bar panel."""

import importlib.util
import math
from pathlib import Path
import unittest

import polars as pl

from prot_loc_benchmark.benchmark import gene_balanced_export as gbx

SETTINGS = [('r1', 'GFP'), ('r2', 'GFP'), ('r3', 'ALL')]


def metric_rows(metric, population, pooled, macro, n=10, genes=4):
    rows = []
    for weighting, values in [('pooled', pooled), ('gene_macro', macro), ('balanced_k3', macro)]:
        for (rep, ch), v in zip(SETTINGS, values):
            rows.append(dict(task='xgb', metric=metric, population=population, representation=rep, channel=ch,
                             weighting=weighting, estimate=v, gene_boot_lo=v - .1, gene_boot_hi=v + .1,
                             n_alleles=n, n_genes=genes))
    return rows


class MainTableChecks(unittest.TestCase):
    def test_hit_rate_side_by_side_and_ranks(self):
        balanced = pl.DataFrame(metric_rows('hit_rate', 'ANY_available', [.5, .3, .1], [.2, .4, .1])
                                + metric_rows('xgb_AUROC_mean', 'complete_pair', [.8, .7, .6], [.7, .75, .6]))
        extra = pl.DataFrame([dict(task='xgb', condition='sidak', cohort='any_available', representation=r, channel=c,
                                   weighting=w, estimate=v, gene_boot_lo=0., gene_boot_hi=1., n_alleles=10, n_genes=4)
                              for w in ['pooled', 'gene_macro'] for (r, c), v in zip(SETTINGS, [.1, .2, .3])])
        table = gbx.hit_rate_table(balanced, extra)
        self.assertEqual(set(table['rule']), {'original_any_available', 'sidak_any_available'})
        original = table.filter(pl.col('rule') == 'original_any_available')
        r1 = original.filter(pl.col('representation') == 'r1').row(0, named=True)
        self.assertEqual((r1['gene_macro'], r1['pooled'], r1['gene_macro_rank'], r1['pooled_rank'], r1['rank_gain_vs_pooled']),
                         (.2, .5, 2, 1, -1))
        self.assertEqual(r1['pooled_n_hits'], 5)
        self.assertEqual(original['gene_macro_rank'].to_list(), [1, 2, 3])  # sorted by primary rank
        scores = gbx.score_table(balanced)
        self.assertEqual(scores.height, 3)
        self.assertEqual(scores.filter(pl.col('representation') == 'r2')['gene_macro_rank'].item(), 1)
        with self.assertRaises(ValueError):
            gbx.hit_rate_table(balanced.filter(pl.col('weighting') != 'pooled'))

    def test_clinical_tables_put_within_gene_first(self):
        within, clinical = [], []
        for rep, ch in SETTINGS:
            for cohort in ['ANY_complete_pair', 'ALL_every_retained_batch']:
                for tier in ['coarse', 'strict']:
                    within.append(dict(task='pa', predictor='clinvar', tier=tier, cohort=cohort, representation=rep, channel=ch,
                                       estimable=True, n_labelled=10, n_pathogenic=6, n_benign=4, n_genes=3, informative_genes=2,
                                       MH_OR=float('inf'), within_TP=3., within_TP_expected=2., within_TP_perm_p=.01,
                                       within_TP_perm_q=.02, pooled_fisher_p=.03, reported_fisher_q=.04,
                                       stratified_AUROC=.7, stratified_AUROC_perm_p=.01, stratified_AUROC_perm_q=.03,
                                       pooled_MWU_p=.02, reported_MWU_q=.05))
                    for weighting in ['pooled', 'gene_weighted', 'balanced_k1']:
                        for metric, value in [('F1', .5), ('AUROC', .65)]:
                            clinical.append(dict(task='pa', predictor='clinvar', tier=tier, cohort=cohort, representation=rep,
                                                 channel=ch, weighting=weighting, metric=metric,
                                                 estimate=value + (.1 if weighting == 'gene_weighted' else 0), lo=0., hi=1.))
        within, clinical = pl.DataFrame(within), pl.DataFrame(clinical)
        binary = gbx.binary_table(within, clinical)
        self.assertEqual(binary.height, 6)
        self.assertEqual(set(binary['cohort']), {'complete_pair_any', 'complete_pair_all'})
        row = binary.row(0, named=True)
        self.assertAlmostEqual(row['gene_weighted_F1'], .6)
        self.assertAlmostEqual(row['pooled_F1'], .5)
        self.assertEqual(row['pooled_fisher_q'], .04)
        self.assertLess(binary.columns.index('within_TP_perm_q'), binary.columns.index('gene_weighted_F1'))
        continuous = gbx.continuous_table(within, clinical)
        self.assertEqual(continuous.height, 6)
        self.assertEqual(set(continuous['tier']), {'coarse', 'strict'})
        self.assertAlmostEqual(continuous['gene_weighted_AUROC'][0], .75)
        self.assertEqual(continuous['within_gene_perm_q'][0], .03)


class PanelChecks(unittest.TestCase):
    def test_bar_panel_layers(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from prot_loc_benchmark.viz.results import bar_panel, significance_mark
        fig, ax = plt.subplots()
        bar_panel(ax, ['a', 'b'], [.2, .4], color='C0', ylabel='y', annotations=['1/5', '2/5'], scale=100)
        self.assertEqual(len(ax.patches), 2)
        self.assertEqual(len(ax.collections), 0)  # pooled default: bars and labels only
        self.assertAlmostEqual(ax.patches[1].get_height(), 40)
        fig2, ax2 = plt.subplots()
        bar_panel(ax2, ['a', 'b'], [.2, .4], lo=[.1, .3], hi=[.3, .5], reference=[.25, .35], secondary=[.3, .3],
                  color='C0', ylabel='y')
        self.assertEqual(len(ax2.collections), 3)  # whiskers, gene-weighted markers, pooled markers
        self.assertIsNotNone(ax2.get_legend())
        plt.close('all')
        self.assertEqual([significance_mark(q) for q in [.001, .03, .2, None, float('nan')]], ['**', '*', '', '', ''])
    def test_latex_number_handles_infinite_odds_ratio(self):
        path = Path(__file__).resolve().parents[1] / 'pipeline/reports' / '25_export_tables.py'
        spec = importlib.util.spec_from_file_location('export_tables', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.number('inf', 'MH_OR'), r'$\infty$')
        self.assertEqual(module.number('nan', 'MH_OR'), '--')
        self.assertEqual(module.number('3.0', 'gene_macro_rank'), '3')
        self.assertEqual(module.number('0.01234', 'within_gene_perm_q'), '0.0123')
        with self.assertRaises(ValueError):
            module.number(str(math.inf), 'pooled_F1')


if __name__ == '__main__':
    unittest.main()
