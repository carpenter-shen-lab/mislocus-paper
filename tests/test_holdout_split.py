import importlib.util
import json
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('make_holdout_split', ROOT / 'analyses/heldout_genes/make_holdout_split.py')
split_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split_module)


class HoldoutSplitTest(unittest.TestCase):
    def genes(self):
        names = [f'G{i:02d}' for i in range(30)] + ['NR0B1', 'PMP22', 'RP2', 'RPS19', 'CCM2']
        frame = pd.DataFrame({'n_variants': [1 + (i % 20) for i in range(len(names))],
                              'any_blb': [i % 3 == 0 for i in range(len(names))]}, index=names)
        frame['variant_bin'] = frame.n_variants.map(split_module.variant_bin)
        frame['stratum'] = frame.variant_bin + '|' + frame.any_blb.map({True: 'BLB', False: 'noBLB'})
        return frame

    def test_bins(self):
        self.assertEqual([split_module.variant_bin(n) for n in (1, 2, 4, 5, 14, 15, 99)],
                         ['1', '2-4', '2-4', '5-14', '5-14', '15+', '15+'])

    def test_forced_and_deterministic(self):
        genes = self.genes()
        held, quotas = split_module.draw(genes)
        self.assertEqual(held, split_module.draw(genes)[0])
        self.assertTrue({'NR0B1', 'PMP22', 'RP2', 'RPS19'} <= set(held))
        self.assertNotIn('CCM2', held)
        for stratum, info in quotas.items():
            members = set(genes.index[genes.stratum == stratum])
            self.assertEqual(len(members & set(held)), info['quota'])

    def test_committed_config_hash(self):
        config = json.loads((ROOT / 'configs/rebuttal_a/holdout_genes_v1.json').read_text())
        self.assertEqual(split_module.canonical_sha256(config['split']), config['split_sha256'])
        self.assertFalse(set(config['split']['held_out_genes']) & set(config['split']['train_genes']))
        self.assertTrue({'NR0B1', 'PMP22', 'RP2', 'RPS19'} <= set(config['split']['held_out_genes']))
        self.assertIn('CCM2', config['split']['train_genes'])


if __name__ == '__main__':
    unittest.main()
