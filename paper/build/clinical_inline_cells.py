"""ClinVar cells of the inline appendix tables (6-5, written by hand in the paper) on all available variants and on complete
pairs (issue #39), for the paper session to update. Table 2 convention since clinical-align (2026-11-17): two-sided within-gene
permutation p (2000 draws, seed 0), BH per task and statistic over the family, from runs/issue-39/clinical-align/clinvar-wg.csv
(scripts/paper_build/clinvar_wg.py). Formerly a one-sided unadjusted p (channel grid) and a two-sided unadjusted p (context-only).

Cells carry $^{*}$ where BH q < 0.05 (user decision 2026-11-17: stars, not p-values, in both tables).
* tab:rebuttal_channel_grid, "ClinVar (XGBoost)": within-gene AUROC weighted by P/B comparisons / gene-balanced (mean of
  per-gene AUROCs), "a$^{*}$ / b$^{*}$". BH family: the settings of Tables 2 and 4 (family "main", 26 XGBoost settings).
* tab:rebuttal_nogfp, "ClinVar within-gene": within-gene AUROC, XGB / PA, starred. BH family: the NOGFP report set
  runs/issue-29/reports/main28 (the #28 settings and the four context-only settings, PA without Intensity GFP; family "nogfp").
Columns: value / value2 = weighted / gene-balanced AUROC, p / p2 = their BH q (two-sided), p_raw / p2_raw = unadjusted
two-sided p, p1 / p1_2 = the former one-sided unadjusted p (comparison only), cell = the cell as typed in the paper.
Usage: python clinical_inline_cells.py OUT_CSV [CLINVAR_WG_CSV]
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import sys
from pathlib import Path

import polars as pl

RUNS = (WORK + 'runs')
GRID = [('SubCell ViT', 'Fine-tuned', 'DNA, GFP', 'subcell_finetuned_bg_vit_s42'),
        ('SubCell ViT', 'Fine-tuned', 'AGP, DNA, GFP', 'subcell_finetuned_rbg_vit_s42'),
        ('SubCell ViT', 'Fine-tuned', 'AGP, Mito, DNA, GFP', 'subcell_finetuned_vit'),
        ('SubCell ViT', 'Frozen', 'DNA, GFP', 'subcell_frozen_bg_vit'),
        ('SubCell ViT', 'Frozen', 'AGP, DNA, GFP', 'subcell_portable_rbg_vit'),
        ('SubCell ViT', 'Frozen', 'AGP, Mito, DNA, GFP', 'subcell_frozen_rybg_vit'),
        ('SubCell MAE', 'Fine-tuned', 'DNA, GFP', 'subcell_finetuned_bg_mae_s42'),
        ('SubCell MAE', 'Fine-tuned', 'AGP, DNA, GFP', 'subcell_finetuned_rbg_mae_s42'),
        ('SubCell MAE', 'Fine-tuned', 'AGP, Mito, DNA, GFP', 'subcell_finetuned_mae'),
        ('SubCell MAE', 'Frozen', 'DNA, GFP', 'subcell_frozen_bg_mae'),
        ('SubCell MAE', 'Frozen', 'AGP, DNA, GFP', 'subcell_portable_rbg_mae'),
        ('SubCell MAE', 'Frozen', 'AGP, Mito, DNA, GFP', 'subcell_frozen_rybg_mae')]
NOGFP = {'cellprofiler': 'CellProfiler', 'vit': 'MorphEM', 'dino_vits16': 'DINOv3 ViT-S', 'dino_vitb16': 'DINOv3 ViT-B'}
FEAT = {'GFP': 'GFP', 'ALL': 'ALL', 'NOGFP': 'Context only'}


def star(q):
    return '$^{*}$' if q < 0.05 else ''


def main(out, src=RUNS / 'issue-39/clinical-align/clinvar-wg.csv'):
    t = pl.read_csv(src).filter(pl.col('predictor') == 'clinvar')
    rows = []
    for cohort in ('any_available', 'complete_pair_any'):
        g = t.filter((pl.col('family') == 'main') & (pl.col('cohort') == cohort) & (pl.col('task') == 'xgb'))
        for model, kind, ch, rep in GRID:
            r = g.filter(pl.col('representation') == rep).row(0, named=True)
            rows.append({'table': 'tab:rebuttal_channel_grid', 'cohort': cohort, 'row': f'{model} {kind} {ch}', 'task': 'xgb',
                         'value': r['w'], 'p': r['q_w'], 'value2': r['m'], 'p2': r['q_m'], 'p_raw': r['p2_w'], 'p2_raw': r['p2_m'],
                         'p1': r['p1_w'], 'p1_2': r['p1_m'], 'cell': f"{r['w']:.2f}{star(r['q_w'])} / {r['m']:.2f}{star(r['q_m'])}"})
        n = t.filter((pl.col('family') == 'nogfp') & (pl.col('cohort') == cohort))
        for r in n.iter_rows(named=True):
            if r['representation'] in NOGFP and r['channel'] in FEAT:
                rows.append({'table': 'tab:rebuttal_nogfp', 'cohort': cohort, 'row': f"{NOGFP[r['representation']]} {FEAT[r['channel']]}",
                             'task': r['task'], 'value': r['w'], 'p': r['q_w'], 'value2': None, 'p2': None, 'p_raw': r['p2_w'], 'p2_raw': None,
                             'p1': r['p1_w'], 'p1_2': None, 'cell': f"{r['w']:.2f}{star(r['q_w'])}"})
    o = pl.DataFrame(rows, infer_schema_length=None)
    o.write_csv(out)
    return o


if __name__ == '__main__':
    o = main(sys.argv[1], *(sys.argv[2:3]))
    pl.Config.set_tbl_rows(80)
    print(o.filter(pl.col('cohort') == 'any_available').drop('cohort'))
