"""Rebuttal #3 held-out-gene preflight and extraction switch (no GPU, no crops)."""
import hashlib
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from prot_loc_benchmark.representations.subcell_extract import holdout_training_evidence
from prot_loc_benchmark.representations.subcell_manifest import (
    PROTOCOL, derive_holdout_preflight, drop_holdout_genes, load_preflight, save_json, sha256,
)


def cohort():
    rows = []
    alleles = ['AAA', 'AAA_Arg1Trp', 'BBB', 'BBB_Gly2Ser', 'BBB_Leu3Pro', 'CCC', 'CCC_Ala4Val']
    for split, plate in (('train', 'P_T1'), ('train', 'P_T2'), ('val', 'P_T3'), ('test', 'P_T4')):
        for allele in alleles:
            for i in range(5):
                rows.append({'cell_id': f'B/{plate}/{allele}/{i}', 'Metadata_gene_allele': allele,
                             'split': split, 'Metadata_Plate': plate, 'batch_id': 'B'})
    frame = pd.DataFrame(rows).sort_values('cell_id').reset_index(drop=True)
    classes = {a: i for i, a in enumerate(sorted(alleles))}
    frame['class_index'] = frame.Metadata_gene_allele.map(classes)
    return frame, classes


def write_preflight(path, frame, classes, validation, crops):
    path.mkdir()
    with tarfile.open(path / 'source.tar.gz', 'x:gz'):
        pass
    frame.to_parquet(path / 'manifest.parquet', index=False)
    save_json(path / 'class_index.json', classes)
    save_json(path / 'validation_ids.json', validation)
    save_json(path / 'preflight.json', {
        'protocol': PROTOCOL, 'release': {'revision': 'r'}, 'release_root': str(crops.parent / 'release'),
        'crops_root': str(crops), 'extraction_sha256': sha256(crops / 'extraction.json'),
        'source_archive_sha256': sha256(path / 'source.tar.gz'), 'manifest_sha256': sha256(path / 'manifest.parquet'),
        'class_index_sha256': sha256(path / 'class_index.json'),
        'validation_ids_sha256': sha256(path / 'validation_ids.json'), 'classes': len(classes),
        'counts': frame.groupby('split').size().to_dict()})


class HoldoutTest(unittest.TestCase):
    def test_drop_removes_reference_and_variants_and_reindexes(self):
        frame, _ = cohort()
        kept, classes = drop_holdout_genes(frame, ['BBB'])
        self.assertFalse(kept.Metadata_gene_allele.str.startswith('BBB').any())
        self.assertEqual(classes, {'AAA': 0, 'AAA_Arg1Trp': 1, 'CCC': 2, 'CCC_Ala4Val': 3})
        self.assertTrue((kept.class_index == kept.Metadata_gene_allele.map(classes)).all())
        self.assertEqual(set(kept.split), {'train', 'val', 'test'})

    def test_unknown_gene_and_untrained_evaluation_alleles_rejected(self):
        frame, _ = cohort()
        with self.assertRaisesRegex(ValueError, 'absent from the cohort'):
            drop_holdout_genes(frame, ['ZZZ'])
        broken = frame[~((frame.Metadata_gene_allele == 'CCC_Ala4Val') & (frame.split == 'train'))]
        with self.assertRaisesRegex(ValueError, 'Evaluation alleles absent from training'):
            drop_holdout_genes(broken, ['BBB'])

    def test_derived_preflight_and_extraction_binding(self):
        frame, classes = cohort()
        validation = frame.loc[frame.split == 'val', 'cell_id'].tolist()[::2]
        split = {'held_out_genes': ['BBB'], 'train_genes': ['AAA', 'CCC']}
        digest = hashlib.sha256(json.dumps(split, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            crops = tmp / 'crops'
            crops.mkdir()
            save_json(crops / 'extraction.json', {'files': {}})
            parent = tmp / 'parent'
            write_preflight(parent, frame, classes, validation, crops)
            config = tmp / 'holdout.json'
            config.write_text(json.dumps({'split': split, 'split_sha256': digest}))
            derived = tmp / 'derived'
            derive_holdout_preflight(parent, derived, config)
            kept, kept_classes, kept_validation, evidence = load_preflight(derived)
            self.assertEqual(len(kept_classes), 4)
            self.assertEqual(kept_validation, [c for c in validation if '/BBB' not in c])
            self.assertEqual(evidence['holdout']['parent_preflight_sha256'], sha256(parent / 'preflight.json'))
            parent_evidence = load_preflight(parent)[3]
            self.assertEqual(holdout_training_evidence(derived, parent, parent_evidence), evidence)
            # A preflight that is not a declared derivative is refused.
            with self.assertRaisesRegex(ValueError, 'not a declared held-out derivative'):
                holdout_training_evidence(parent, parent, parent_evidence)
            bad = json.loads(config.read_text())
            bad['split']['held_out_genes'] = ['CCC']
            config.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, 'split hash mismatch'):
                derive_holdout_preflight(parent, tmp / 'derived2', config)


if __name__ == '__main__':
    unittest.main()
