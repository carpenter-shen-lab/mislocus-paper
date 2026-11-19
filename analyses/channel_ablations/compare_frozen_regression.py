#!/usr/bin/env python3
"""Plan 3 four-channel regression: ported extractor (rybg) vs the September 4ch frozen run.

1. Pilot exports (first 16 cells per batch/split, batch size 16) from the ported extractor vs
   the September pilot exports: same ordered cell IDs, identical metadata, and identical
   embeddings (max |diff| reported; the gate requires 0).
2. Optionally, the 36 parity cells' rybg embeddings (``subcell_frozen_parity.py --save-embeddings``)
   vs the same cells' rows in the September production export (different GPU batch grouping, so
   this is reported, not required to be 0).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

BATCHES = ['2024_01_23_Batch_7', '2024_02_06_Batch_8', '2025_01_27_Batch_13',
           '2025_01_28_Batch_14', '2025_03_17_Batch_15', '2025_03_17_Batch_16']
FEATURES = [f'SubCell_{i}' for i in range(1536)]


def compare_pilot(new, old):
    out = {}
    for batch in BATCHES:
        a = pq.read_table(Path(new) / batch / 'embeddings.parquet').to_pandas()
        b = pq.read_table(Path(old) / batch / 'embeddings.parquet').to_pandas()
        meta = [c for c in b if c.startswith('Metadata_')]
        assert list(a.columns) == list(b.columns), batch
        pd.testing.assert_frame_equal(a[meta], b[meta])
        diff = np.abs(a[FEATURES].to_numpy() - b[FEATURES].to_numpy())
        out[batch] = {'cells': len(a), 'max_abs_diff': float(diff.max()),
                      'bit_identical': bool(np.array_equal(a[FEATURES].to_numpy(), b[FEATURES].to_numpy()))}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pilot', nargs=3, action='append', metavar=('FAMILY', 'NEW', 'SEPTEMBER'), required=True)
    p.add_argument('--parity-npz')
    p.add_argument('--parity-json')
    p.add_argument('--production-root', help='September export root holding subcell_frozen_rybg_v2_<family>/')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    report = {'pilot': {}, 'parity_vs_production': {}}
    for family, new, old in args.pilot:
        report['pilot'][family] = compare_pilot(new, old)
    if args.parity_npz:
        saved = np.load(args.parity_npz)
        ids = json.load(open(args.parity_json))['input']['cell_ids']
        for family in ('mae', 'vit'):
            rows = []
            for cell in ids:
                batch = cell.split('/')[0]
                table = pq.read_table(Path(args.production_root) / f'subcell_frozen_rybg_v2_{family}' / batch / 'embeddings.parquet',
                                      columns=['Metadata_BatchQualifiedCellID', *FEATURES],
                                      filters=[('Metadata_BatchQualifiedCellID', '==', cell)]).to_pandas()
                assert len(table) == 1, cell
                rows.append(table[FEATURES].to_numpy()[0])
            diff = np.abs(saved[family] - np.stack(rows))
            report['parity_vs_production'][family] = {'cells': len(ids), 'max_abs_diff': float(diff.max()),
                                                      'bit_identical': bool((diff == 0).all())}
    report['pilot_gate_passed'] = all(v['bit_identical'] for fam in report['pilot'].values() for v in fam.values())
    Path(args.output).write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, indent=1))
    raise SystemExit(0 if report['pilot_gate_passed'] else 1)


if __name__ == '__main__':
    main()
