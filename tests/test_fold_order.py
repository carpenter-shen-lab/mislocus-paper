"""Fold numbering must not depend on row order or polars hash-group order."""
import unittest
import polars as pl
from prot_loc_benchmark.classification.cv import generate_folds_single_rep, generate_folds_multi_rep


def frame(seed):
    rows = [(f'{m}_P{p}', m, w) for m in ['map_B', 'map_A'] for p in range(1, 5) for w in ['A01', 'B02']]
    df = pl.DataFrame(rows, schema=['Metadata_Plate', 'Metadata_plate_map_name', 'Metadata_well_position'], orient='row')
    return df.sample(fraction=1.0, shuffle=True, seed=seed)


class FoldOrder(unittest.TestCase):
    def test_single_rep_fold_ids_follow_sorted_platemaps(self):
        expected = None
        for seed in range(40):
            folds = [(f.fold_id, tuple(f.test_plates), tuple(f.train_plates)) for f in generate_folds_single_rep(frame(seed))]
            self.assertEqual([f[1][0] for f in folds[:4]], [f'map_A_P{p}' for p in range(1, 5)])
            expected = expected or folds
            self.assertEqual(folds, expected)

    def test_multi_rep_plate_lists_sorted(self):
        df = pl.DataFrame({'Metadata_Plate': ['p2', 'p1'] * 4, 'Label': [1, 0] * 4,
                           'Metadata_well_position': ['A01', 'A02', 'B01', 'B02', 'C01', 'C02', 'D01', 'D02']})
        for seed in range(10):
            for fold in generate_folds_multi_rep(df.sample(fraction=1.0, shuffle=True, seed=seed)):
                self.assertEqual(fold.test_plates, ['p1', 'p2'])


if __name__ == '__main__':
    unittest.main()
