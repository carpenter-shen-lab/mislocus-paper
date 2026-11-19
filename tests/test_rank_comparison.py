"""Paired-bootstrap rank comparison contracts on small hand-checkable fixtures."""

import unittest

import numpy as np

from prot_loc_benchmark.benchmark import rank_comparison as rc


class WeightedStatistics(unittest.TestCase):
    def test_median_matches_numpy_at_unit_weights(self):
        rng = np.random.default_rng(0)
        for n in (1, 2, 7, 10):
            x = rng.normal(size=n)
            self.assertAlmostEqual(rc.weighted_median(x, np.ones((1, n), int))[0], np.median(x))

    def test_median_equals_expanded_multiset(self):
        x = np.array([3.0, 1.0, 2.0, 10.0])
        w = np.array([[0, 2, 1, 3], [1, 0, 0, 1], [0, 0, 0, 0]])
        out = rc.weighted_median(x, w)
        self.assertAlmostEqual(out[0], np.median([1, 1, 2, 10, 10, 10]))
        self.assertAlmostEqual(out[1], 6.5)
        self.assertTrue(np.isnan(out[2]))
        with self.assertRaises(ValueError):
            rc.weighted_median(x, np.array([[0.5, 1, 1, 1]]))

    def test_mean_and_gene_macro(self):
        values = np.array([1.0, 0.0, 0.0, 1.0])
        genes = np.array([0, 0, 0, 2])  # gene 1 absent from this task
        self.assertAlmostEqual(rc.weighted_mean(values, np.ones((1, 4)))[0], .5)
        self.assertAlmostEqual(rc.gene_macro_mean(values, genes, np.ones((1, 3)))[0], (1 / 3 + 1) / 2)
        # Drawing gene 0 twice and gene 2 never leaves only gene 0's mean.
        self.assertAlmostEqual(rc.gene_macro_mean(values, genes, np.array([[2, 1, 0]]))[0], 1 / 3)
        # A draw of only the absent gene has no estimate.
        self.assertTrue(np.isnan(rc.gene_macro_mean(values, genes, np.array([[0, 3, 0]]))[0]))

    def test_hpa_location_score(self):
        nap = np.array([.2, -.4, .1, .3, .9])
        loc = np.array([0, 0, 1, 1, -1])  # last query is outside the displayed locations
        self.assertAlmostEqual(rc.hpa_location_score(nap, loc, 2, np.ones((1, 5)))[0], (0 + .2) / 2)
        self.assertAlmostEqual(rc.hpa_location_score(nap, loc, 2, np.ones((1, 5)), floor=False)[0], (-.1 + .2) / 2)
        # Only location 1 drawn: location 0 is skipped, not counted as zero.
        self.assertAlmostEqual(rc.hpa_location_score(nap, loc, 2, np.array([[0, 0, 1, 1, 1]]))[0], .2)


class Rankings(unittest.TestCase):
    def test_descending_ranks(self):
        self.assertEqual(rc.descending_ranks([.1, .9, .5, .5]).tolist(), [4, 1, 2.5, 2.5])
        self.assertEqual(rc.descending_ranks(np.array([[1, 2], [2, 1]])).tolist(), [[2, 1], [1, 2]])

    def test_correlations(self):
        out = rc.rank_correlations([1, 2, 3, 4], [10, 20, 30, 40])
        self.assertAlmostEqual(out['spearman'], 1)
        self.assertAlmostEqual(out['kendall'], 1)
        boot = rc.bootstrap_rank_correlations(np.array([[1, 2, 3], [1, 2, np.nan]]), np.array([[3, 2, 1], [1, 2, 3]]))
        self.assertAlmostEqual(boot['spearman'][0], -1)
        self.assertTrue(np.isnan(boot['kendall'][1]))

    def test_pairwise_order(self):
        labels = ['x', 'y']
        point_a, point_b = np.array([2., 1.]), np.array([1., 2.])
        boot_a = np.array([[2, 1], [1, 2], [1, 1], [3, 0]], float)
        boot_b = np.array([[1, 2], [1, 2], [0, 1], [2, 1]], float)
        (row,) = rc.pairwise_order(point_a, point_b, boot_a, boot_b, labels)
        self.assertTrue(row['discordant'])
        self.assertEqual((row['a_order'], row['b_order']), (1, -1))
        self.assertAlmostEqual(row['p_a_flip'], (0 + 1 + .5 + 0) / 4)
        self.assertAlmostEqual(row['p_b_flip'], (0 + 0 + 0 + 1) / 4)
        self.assertAlmostEqual(row['p_tasks_disagree'], (1 + 0 + .5 + 0) / 4)


if __name__ == '__main__':
    unittest.main()
