"""Verify a plan 3 frozen SubCell export against its receipt and the 4ch frozen reference export.

Checks, per batch: file sha256 equals the receipt; row count; the ordered cell-ID digest recomputed from
the file equals the receipt and the 4ch reference receipt (same cells, same order); the cell-ID column
equals the reference file's cell-ID column; 1536 float32 feature columns, all finite. Export-level:
status complete, no constant cells, channel config and weights digest as declared in the job file.
Writes a JSON report and exits non-zero on any failure.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ID = 'Metadata_BatchQualifiedCellID'
CHANNELS = {'bg': ['dna', 'gfp'], 'rbg': ['agp', 'dna', 'gfp'], 'rybg': ['agp', 'mito', 'dna', 'gfp']}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 24), b''):
            digest.update(block)
    return digest.hexdigest()


def cell_ids(path: Path) -> list[str]:
    return pq.read_table(path, columns=[ID]).column(ID).to_pylist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='4ch frozen export of the same family')
    parser.add_argument('--jobs', type=Path, required=True, help='configs/rebuttal_b/plan3-extraction-jobs.json')
    parser.add_argument('--name', required=True, help='e.g. subcell_frozen_rbg_vit')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = json.loads((args.export / 'extraction.json').read_text())
    reference = json.loads((args.reference / 'extraction.json').read_text())
    job = {j['name']: j for j in json.loads(args.jobs.read_text())['jobs']}[args.name]
    channels = args.name.split('_')[2]
    failures = []

    def check(ok: bool, message: str):
        if not ok:
            failures.append(message)

    check(receipt.get('status') == 'complete', 'status not complete')
    check(receipt.get('constant_cell_ids') == [], 'constant cells present')
    check(receipt['channel_config'] == {'name': channels, 'channels': CHANNELS[channels]} and job['channels'] == CHANNELS[channels],
          'channel config mismatch')
    check(receipt['frozen_sha256'] == job['weights_sha256'], 'weights digest mismatch')
    check(receipt['family'] == args.name.rsplit('_', 1)[1] == reference['family'], 'family mismatch')
    check(receipt.get('pilot_cells_per_split') is None and receipt['split'] == 'all', 'not a full export')
    check(set(receipt['outputs']) == set(reference['outputs']), 'batch set differs from reference')
    batches = {}
    for batch in sorted(receipt['outputs']):
        out, ref = receipt['outputs'][batch], reference['outputs'][batch]
        path = args.export / batch / 'embeddings.parquet'
        meta = pq.ParquetFile(path)
        features = [f for f in meta.schema_arrow.names if f.startswith('SubCell_')]
        ids = cell_ids(path)
        ids_digest = hashlib.sha256(''.join(i + '\n' for i in ids).encode()).hexdigest()
        ref_ids_equal = ids == cell_ids(args.reference / batch / 'embeddings.parquet')
        finite, rows = True, 0
        for table in meta.iter_batches(batch_size=65536, columns=features):
            matrix = np.column_stack([table.column(f).to_numpy() for f in features])
            finite &= bool(np.isfinite(matrix).all())
            rows += len(matrix)
        dtypes = {str(meta.schema_arrow.field(f).type) for f in features}
        row = {'cells': len(ids), 'receipt_cells': out['cells'], 'reference_cells': ref['cells'],
               'sha256': sha256(path), 'receipt_sha256': out['sha256'], 'ordered_cell_ids_sha256': ids_digest,
               'receipt_ordered_cell_ids_sha256': out['ordered_cell_ids_sha256'],
               'reference_ordered_cell_ids_sha256': ref['ordered_cell_ids_sha256'],
               'cell_ids_equal_reference_file': ref_ids_equal, 'feature_columns': len(features),
               'feature_dtypes': sorted(dtypes), 'all_finite': finite, 'split_counts_equal_reference': out['split_counts'] == ref['split_counts']}
        batches[batch] = row
        check(row['sha256'] == out['sha256'], f'{batch}: sha256 differs from receipt')
        check(len(ids) == rows == out['cells'] == ref['cells'], f'{batch}: row count mismatch')
        check(ids_digest == out['ordered_cell_ids_sha256'] == ref['ordered_cell_ids_sha256'], f'{batch}: ordered cell IDs differ')
        check(ref_ids_equal, f'{batch}: cell-ID column differs from reference file')
        check(len(features) == 1536 and dtypes == {'float'}, f'{batch}: feature columns/dtype')
        check(finite, f'{batch}: non-finite features')
        check(row['split_counts_equal_reference'], f'{batch}: split counts differ')
    report = {'name': args.name, 'export': str(args.export), 'reference': str(args.reference),
              'extraction_json_sha256': sha256(args.export / 'extraction.json'), 'channels': channels,
              'weights_sha256': receipt['frozen_sha256'], 'preprocessing': receipt['preprocessing'],
              'total_cells': sum(b['cells'] for b in batches.values()), 'batches': batches,
              'failures': failures, 'passed': not failures}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'name': args.name, 'passed': not failures, 'failures': failures, 'total_cells': report['total_cells']}))
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
