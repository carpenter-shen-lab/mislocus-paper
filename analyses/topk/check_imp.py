import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host (paper/paths.py); set MISLOCUS_DATA and
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / 'paper'))  # MISLOCUS_WORK (outputs and unreleased inputs)
from paths import WORK, RUN002, WS  # noqa: E402,F401
import json, glob
import polars as pl
for d in sorted(glob.glob(WORK + 'runs/issue-7/topk/out/importance/*/*/')):
    m = pl.read_parquet(d + 'classifiers.parquet')
    j = json.load(open(d + 'done.json'))
    print(d.split('/')[-3], d.split('/')[-2], m.height, int(m['eligible'].sum()),
          'auroc med %.3f' % m.filter('eligible')['auroc'].median(),
          'test plates', sorted(m['test_plate'].str.slice(-2).unique().to_list()),
          'train has T4', m['train_plates'].str.contains('T4').any(), 't4_rows_used', j['t4_rows_used'])
