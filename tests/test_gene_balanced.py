"""Gene-balanced weighting contracts on small hand-checkable fixtures."""

import unittest

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

from prot_loc_benchmark.benchmark import gene_balanced as gb
from prot_loc_benchmark.workflows.clinical import benjamini_hochberg as clinical_bh

GENES = np.array(['A'] * 4 + ['B', 'C'], dtype=object)


class GeneBalancedChecks(unittest.TestCase):
    def test_gene_identity(self):
        self.assertEqual(gb.gene_from_allele(['TP53_Arg175His', 'PMP22_Ser72Leu_x']).tolist(), ['TP53', 'PMP22'])
        for bad in ['TP53', '_Arg', 'TP53_', None]:
            with self.assertRaises(ValueError):
                gb.gene_from_allele([bad])

    def test_imbalance_summary(self):
        summary = gb.imbalance_summary(GENES, top=1)
        self.assertEqual((summary['n_alleles'], summary['n_genes'], summary['max_per_gene']), (6, 3, 4))
        self.assertAlmostEqual(summary['top1_share'], 4 / 6)
        self.assertAlmostEqual(summary['effective_n_genes'], 36 / 18)
        self.assertEqual(summary['top1_genes'], 'A:4')
        self.assertAlmostEqual(gb.imbalance_summary(['A', 'B'])['gini_alleles_per_gene'], 0)

    def test_masks_select_min_k_per_gene(self):
        _, codes, counts = gb.gene_codes(GENES)
        rng = np.random.default_rng(1)
        for k in [1, 2, 3, 5]:
            masks = gb.balanced_masks(codes, k, 200, rng)
            per_gene = np.stack([masks[:, codes == g].sum(1) for g in range(3)], 1)
            self.assertTrue((per_gene == np.minimum(k, counts)).all())
        # Every allele of the large gene is eventually drawn with k=1.
        self.assertTrue(gb.balanced_masks(codes, 1, 200, rng)[:, :4].any(0).all())

    def test_balanced_means(self):
        values = np.array([[1, 0], [1, 0], [1, 0], [1, 0], [0, 1], [0, 1]], float)
        out = gb.balanced_means(values, GENES, ks=(1, 3), n_draws=50, n_boot=200, seed=0)
        np.testing.assert_allclose(out['pooled']['estimate'], [4 / 6, 2 / 6])
        np.testing.assert_allclose(out['gene_macro']['estimate'], [1 / 3, 2 / 3])
        np.testing.assert_allclose(out['balanced_k1']['estimate'], out['gene_macro']['estimate'])
        np.testing.assert_allclose(out['balanced_k3']['estimate'], [3 / 5, 2 / 5])
        # Within-gene constant values: every draw equals the expectation.
        np.testing.assert_allclose(out['balanced_k3']['draws'], np.tile([3 / 5, 2 / 5], (50, 1)))
        self.assertTrue((out['pooled']['boot_lo'] <= out['pooled']['estimate']).all())
        varying = np.array([0, 1, 2, 3, 10, 20], float)
        k1 = gb.balanced_means(varying, GENES, ks=(1,), n_draws=4000, n_boot=10, seed=3)['balanced_k1']
        self.assertAlmostEqual(k1['estimate'][0], (1.5 + 10 + 20) / 3)
        self.assertAlmostEqual(k1['draw_mean'][0], k1['estimate'][0], delta=.1)

    def test_weighted_auroc_matches_reference(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 40)
        x = np.round(rng.normal(size=(40, 2)), 1)  # ties
        w = rng.random(40)
        got = gb.weighted_auroc(y, x, np.stack([np.ones(40), w]))
        for s in range(2):
            self.assertAlmostEqual(got[0, s], roc_auc_score(y, x[:, s]))
            self.assertAlmostEqual(got[1, s], roc_auc_score(y, x[:, s], sample_weight=w))
            u = mannwhitneyu(x[y == 1, s], x[y == 0, s]).statistic
            self.assertAlmostEqual(got[0, s], u / (y.sum() * (1 - y).sum()))

    def test_gene_weighted_agreement(self):
        # Gene A: 3 pathogenic hits + 1 benign hit; B: benign non-hit; C: pathogenic non-hit.
        y = np.array([1, 1, 1, 0, 0, 1])
        hits = np.array([[1], [1], [1], [1], [0], [0]], float)
        scores = np.array([[.9], [.8], [.7], [.95], [.1], [.2]])
        out = gb.balanced_agreement(y, hits, scores, GENES, ks=(1,), n_draws=100, n_boot=100, seed=0)
        pooled = out['pooled']
        self.assertAlmostEqual(pooled['precision']['estimate'][0], 3 / 4)
        self.assertAlmostEqual(pooled['recall']['estimate'][0], 3 / 4)
        weighted = out['gene_weighted']
        # Gene weights 1/4 (A) and 1 (B, C): TP=.75, FP=.25, P=.75+1, B=.25+1.
        self.assertAlmostEqual(weighted['precision']['estimate'][0], .75)
        self.assertAlmostEqual(weighted['recall']['estimate'][0], .75 / 1.75)
        self.assertAlmostEqual(weighted['F1']['estimate'][0], 1.5 / (1.5 + .25 + 1))
        self.assertAlmostEqual(weighted['hit_rate_benign']['estimate'][0], .25 / 1.25)
        tests = gb.pooled_tests(y, hits, scores)
        self.assertTrue(0 < tests['fisher_p'][0] <= 1 and 0 < tests['MWU_p'][0] <= 1)

    def test_within_gene_removes_between_gene_signal(self):
        genes = np.array(['A'] * 5 + ['B'] * 5, dtype=object)
        y = np.array([1] * 5 + [0] * 5)
        scores = np.array([[.9], [.8], [.85], [.95], [.7], [.1], [.2], [.3], [.15], [.05]])
        hits = (scores > .5).astype(float)
        pooled = gb.balanced_agreement(y, hits, scores, genes, ks=(1,), n_draws=10, n_boot=10)['pooled']
        self.assertEqual(pooled['AUROC']['estimate'][0], 1)
        confounded = gb.within_gene_agreement(y, hits, scores, genes, n_perm=50)
        self.assertEqual(confounded['informative_genes'], 0)
        self.assertTrue(np.isnan(confounded['stratified_AUROC']).all())
        # Within-gene separation in two informative genes.
        y = np.array([1, 1, 1, 0, 0, 1, 1, 0, 0, 0])
        scores = np.array([[.9], [.8], [.85], [.2], [.1], [.7], [.6], [.3], [.2], [.25]])
        hits = (scores > .5).astype(float)
        result = gb.within_gene_agreement(y, hits, scores, genes, n_perm=500, seed=1)
        self.assertEqual(result['informative_genes'], 2)
        self.assertEqual(result['stratified_AUROC'][0], 1)
        self.assertEqual(result['within_TP'][0], 5)
        self.assertAlmostEqual(result['within_TP_expected'][0], 3 * 3 / 5 + 2 * 2 / 5)
        self.assertLess(result['stratified_AUROC_perm_p'][0], .05)
        self.assertLess(result['within_TP_perm_p'][0], .05)
        self.assertTrue(np.isinf(result['MH_OR'][0]))

    def test_permutation_preserves_gene_margins(self):
        _, codes, _ = gb.gene_codes(GENES)
        y = np.array([1, 0, 1, 0, 1, 0])
        permuted = gb._permute_within(y, codes, np.random.default_rng(0))
        for g in range(3):
            self.assertEqual(permuted[codes == g].sum(), y[codes == g].sum())

    def test_ranking_agreement_and_bh(self):
        ref = np.array([.9, .8, .7, .1])
        self.assertEqual(gb.ranking_agreement(ref, ref), {'kendall_tau': 1.0, 'top1_overlap': 1, 'top3_overlap': 3})
        swapped = gb.ranking_agreement(ref, np.array([.8, .9, .7, .1]))
        self.assertEqual(swapped['top1_overlap'], 0)
        self.assertAlmostEqual(swapped['kendall_tau'], 4 / 6)
        stability = gb.draw_rank_stability(ref, np.stack([ref, ref[::-1]]))
        self.assertEqual(stability['top1_same_fraction'], .5)
        p = [.01, .04, .03, .2]
        np.testing.assert_allclose(gb.benjamini_hochberg(p), clinical_bh(p))


if __name__ == '__main__':
    unittest.main()
