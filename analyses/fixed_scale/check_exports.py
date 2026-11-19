#!/usr/bin/env python3
"""Gates for the #36 fixed-scale extraction.

``pilot``: the per-cell (cell-minmax) pilot of this branch's extractor must equal the #4 plan 3
pilot of the same channel config and family (same cells, same batch grouping). Bit identity is
reported; the gate is max |diff| <= 1e-4 (the plan 3 SubCellPortable parity tolerance). The
fixed-scale pilot must cover the same cells, be finite and non-constant; its clipping fractions
and its per-feature correlation with the per-cell pilot are reported.

``export``: a production export must have, per batch, the same ordered cell IDs as the
reference export (plan 3 per-cell export of the same channel config), 1536 finite float32
features, status complete, the declared normalization and scale-table hash, and no constant cells.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ID = 'Metadata_BatchQualifiedCellID'
FEATS = [f'SubCell_{i}' for i in range(1536)]


def read(path):
    df = pd.read_parquet(path)
    return df[ID].tolist(), df[FEATS].to_numpy(np.float32), df.drop(columns=FEATS)


def batches(export):
    return sorted(p.name for p in Path(export).iterdir() if (p / 'embeddings.parquet').is_file())


def pilot(a):
    report, ok = {'percell_vs_plan3': {}, 'fixed': {}}, True
    for b in batches(a.reference):
        ids_r, x_r, meta_r = read(Path(a.reference) / b / 'embeddings.parquet')
        ids_p, x_p, meta_p = read(Path(a.percell) / b / 'embeddings.parquet')
        ids_f, x_f, _ = read(Path(a.fixed) / b / 'embeddings.parquet')
        same = ids_r == ids_p == ids_f
        diff = float(np.abs(x_r - x_p).max()) if ids_r == ids_p else float('inf')
        report['percell_vs_plan3'][b] = {'cells': len(ids_r), 'same_cells_and_order': same, 'bit_identical': bool(np.array_equal(x_r, x_p)),
                                         'metadata_identical': bool(meta_r.equals(meta_p)), 'max_abs_diff': diff}
        finite = bool(np.isfinite(x_f).all())
        nonconst = bool((x_f.std(0) > 0).all())
        corr = float(np.median([np.corrcoef(x_f[:, j], x_p[:, j])[0, 1] for j in range(0, 1536, 8)]))
        report['fixed'][b] = {'finite': finite, 'nonconstant_features': nonconst,
                              'median_feature_corr_with_percell_pilot': corr,
                              'max_abs_diff_from_percell': float(np.abs(x_f - x_p).max())}
        ok &= same and diff <= 1e-4 and finite and nonconst
    receipt = json.loads((Path(a.fixed) / 'pilot.json').read_text())
    report['fixed_receipt'] = {k: receipt.get(k) for k in ('preprocessing', 'normalization', 'constant_cell_ids')}
    clip = receipt.get('clipping', {})
    report['fixed_clipping_mean'] = {side: {c: float(np.mean([v[side][c] for v in clip.values()])) for c in next(iter(clip.values()))[side]}
                                     for side in ('fraction_clipped_low', 'fraction_clipped_high')} if clip else None
    report['passed'] = bool(ok and receipt.get('normalization', {}).get('name') == 'plate-fixed')
    return report


def export(a):
    rec = json.loads((Path(a.export) / 'extraction.json').read_text())
    ref = json.loads((Path(a.reference) / 'extraction.json').read_text())
    report, ok = {'batches': {}}, rec.get('status') == 'complete'
    norm = rec.get('normalization', {})
    ok &= norm.get('name') == 'plate-fixed' and norm.get('scale_table_sha256') == a.scale_table_sha256
    ok &= not rec.get('constant_cell_ids')
    for b in batches(a.reference):
        f = Path(a.export) / b / 'embeddings.parquet'
        same_digest = rec['outputs'][b]['ordered_cell_ids_sha256'] == ref['outputs'][b]['ordered_cell_ids_sha256']
        ids = pq.read_table(f, columns=[ID]).column(0).to_pylist()
        ids_ref = pq.read_table(Path(a.reference) / b / 'embeddings.parquet', columns=[ID]).column(0).to_pylist()
        schema = pq.read_schema(f)
        cols_ok = all(str(schema.field(c).type) == 'float' for c in FEATS)
        finite = True
        pf = pq.ParquetFile(f)
        for i in range(pf.num_row_groups):
            x = pf.read_row_group(i, columns=FEATS).to_pandas().to_numpy(np.float32)
            finite &= bool(np.isfinite(x).all())
        report['batches'][b] = {'cells': len(ids), 'ordered_ids_equal_reference': ids == ids_ref,
                                'receipt_digest_equals_reference': same_digest, 'float32_1536': cols_ok, 'finite': finite}
        ok &= ids == ids_ref and same_digest and cols_ok and finite
    report.update(total_cells=sum(v['cells'] for v in report['batches'].values()), normalization=norm,
                  preprocessing=rec.get('preprocessing'), constant_cells=len(rec.get('constant_cell_ids', [])), passed=bool(ok))
    clip = rec.get('clipping', {})
    if clip:
        cells = {p: v['cells'] for p, v in clip.items()}
        total = sum(cells.values())
        report['clipping_cell_weighted'] = {side: {c: sum(v[side][c] * cells[p] for p, v in clip.items()) / total
                                                   for c in next(iter(clip.values()))[side]}
                                            for side in ('fraction_clipped_low', 'fraction_clipped_high')}
        report['clipping_max_plate'] = {side: {c: max(v[side][c] for v in clip.values()) for c in next(iter(clip.values()))[side]}
                                        for side in ('fraction_clipped_low', 'fraction_clipped_high')}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pilot')
    p.add_argument('--reference', required=True)
    p.add_argument('--percell', required=True)
    p.add_argument('--fixed', required=True)
    e = sub.add_parser('export')
    e.add_argument('--export', required=True)
    e.add_argument('--reference', required=True)
    e.add_argument('--scale-table-sha256', required=True)
    for s in (p, e):
        s.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    report = pilot(a) if a.cmd == 'pilot' else export(a)
    a.output.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({'passed': report['passed']}))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
