"""Sensitivity: HPA summary without the three sperm-tail labels (End/Mid/Principal-piece), which share genes."""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host (paper/paths.py); set MISLOCUS_DATA and
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / 'paper'))  # MISLOCUS_WORK (outputs and unreleased inputs)
from paths import WORK, RUN002, WS  # noqa: E402,F401
import sys
import polars as pl
sys.path.insert(0, WORK + 'runs/issue-7/hpa')
from hpa_table import SETTINGS
rows = []
for key, label, d, ch, grp in SETTINGS:
    dc = pl.read_csv(d / 'display.csv').filter(pl.col('channel') == ch)
    sub = dc.filter(~pl.col('hpa_location').str.contains('piece'))
    rows.append(dict(setting=key, n_sig_21=int(dc['below_corrected_p_hpa'].sum()), n_sig_18=int(sub['below_corrected_p_hpa'].sum()),
                     sperm_sig=int(dc.filter(pl.col('hpa_location').str.contains('piece'))['below_corrected_p_hpa'].sum()),
                     mean_21=dc['display_mAP_hpa_norm'].mean(), mean_18=sub['display_mAP_hpa_norm'].mean()))
t = pl.DataFrame(rows).sort('mean_18', descending=True)
t.write_csv(sys.argv[1])
with pl.Config(tbl_rows=50, tbl_width_chars=200):
    print(t)
