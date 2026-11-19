"""az7x Q3 evidence: plate composition of HPA reference cells in run 002."""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host (paper/paths.py); set MISLOCUS_DATA and
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / 'paper'))  # MISLOCUS_WORK (outputs and unreleased inputs)
from paths import WORK, RUN002, WS  # noqa: E402,F401
import json, sys
import polars as pl

R002 = RUN002 + ''
out = {}
for model in ['cellprofiler', 'cytoself', 'vit', 'subcell_finetuned_vit', 'subcell_finetuned_mae',
              'subcell_portable_rbg_vit', 'subcell_portable_rbg_mae']:
    a = json.load(open(f'{R002}/pooled/{model}/artifact.json'))
    ev = json.load(open(f'{R002}/scores/hpa/{model}/evaluation.json'))
    f = pl.scan_parquet(f'{R002}/pooled/{model}/features.parquet').select('Metadata_Plate', 'Metadata_node_type', 'Metadata_Batch').collect()
    comp = (f.with_columns(pl.col('Metadata_Plate').str.slice(-2).alias('rep'))
            .group_by('rep', 'Metadata_node_type').len().sort('rep', 'Metadata_node_type'))
    sel = f.filter((pl.col('Metadata_node_type') == 'disease_wt') & pl.col('Metadata_Plate').str.ends_with('T4'))
    out[model] = {
        'pool_selection': {k: v for k, v in a.items() if k not in ('provenance',)},
        'hpa_details': ev['details'],
        'pooled_rows': f.height,
        'composition': comp.to_dicts(),
        'disease_wt_T4_cells': sel.height,
        'disease_wt_T4_batches': sorted(sel['Metadata_Batch'].unique().to_list()),
        'disease_wt_all_plates_cells': f.filter(pl.col('Metadata_node_type') == 'disease_wt').height,
    }
    print(model, f.height, out[model]['disease_wt_T4_cells'], ev['details']['reference_cells'], out[model]['disease_wt_all_plates_cells'])
json.dump(out, open(sys.argv[1], 'w'), indent=1, default=str)
