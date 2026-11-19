# Paper assets and their builders

All are written by `pixi run paper` (`paper/make_paper.py`) into `build/paper/` and checked against `paper/MANIFEST.json`.

| Asset | Builder |
|---|---|
| `figures/supplement_figures/platemap_B13A7A8P1_R1.png` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/rebuttal_v2/hits-screening.tex` | `paper/build/hits_tables.py` |
| `figures/rebuttal_v2/supp-submitted-revised.tex` | `paper/build/generators/build_table_38.py` |
| `figures/rebuttal_v2/controls-xgb-cellprofiler.pdf` | `paper/items/build_paper_items.py (#28 item `controls-xgb-cellprofiler`)` |
| `figures/rebuttal_v2/controls-xgb-subcell_portable_rbg_mae.pdf` | `paper/items/build_paper_items.py (#28 item `controls-xgb-subcell_portable_rbg_mae`)` |
| `figures/rebuttal_v2/controls-pa-cellprofiler.pdf` | `paper/items/build_paper_items.py (#28 item `controls-pa-cellprofiler`)` |
| `figures/rebuttal_v2/controls-pa-subcell_portable_rbg_mae.pdf` | `paper/items/build_paper_items.py (#28 item `controls-pa-subcell_portable_rbg_mae`)` |
| `figures/rebuttal_v2/shap-GFP.pdf` | `paper/items/build_paper_items.py (#28 item `shap-GFP`)` |
| `figures/rebuttal_v2/shap-ALL.pdf` | `paper/items/build_paper_items.py (#28 item `shap-ALL`)` |
| `figures/rebuttal_v2/correlation-xgb.pdf` | `paper/build/generators/build_allsettings_figures.py` |
| `figures/rebuttal_v2/correlation-pa.pdf` | `paper/build/generators/build_allsettings_figures.py` |
| `figures/rebuttal_v2/topk-nested.pdf` | `paper/build/generators/plot_topk_floored.py` |
| `figures/rebuttal_v2/table2auc-xgb-all.tex` | `paper/build/predictor_tables.py, layout_tables.py` |
| `figures/rebuttal_v2/table2auc-pa-all.tex` | `paper/build/predictor_tables.py, layout_tables.py` |
| `figures/rebuttal_v2/supp-hpa.tex` | `paper/items/build_paper_items.py (supp-hpa) + paper/build/extend_channel_grid.py` |
| `figures/rebuttal_v2/paired-cells.pdf` | `released paper run (results/analyses/paired-cells/paper; analyses/paired_cells/33_paired_cell_panels.py --paper)` |
| `figures/rebuttal_v2/supp-track3.tex` | `paper/items/build_paper_items.py + generators/clip_pa_track3.py + track3_rows.py` |
| `figures/rebuttal_v2/manual-scoring-examples.pdf` | static (`paper/static/`): its builder needs the individual blinded-rater answers (not released); pinned sha256 |
| `figures/rebuttal_v2/heldout-profile.tex` | `paper/build/generators/heldout_profile.py (majority labels)` |
| `figures/main_figures/Figure1_MisLocus_NeurIPS.png` | static (`paper/static/`): hand-made overview figure, pinned sha256 |
| `figures/paper_figures/axis1_xgb/figure_t4_gfp_only.png` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/paper_figures/axis1_xgb/figure_t4_pb_split_gfp_only.png` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/paper_figures/axis2_pa/figure_t4_gfp_only.png` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/paper_figures/axis2_pa/figure_t4_pb_split_gfp_only.png` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/rebuttal_v2/hpa-main.pdf` | `paper/build/generators/build_hpa_main.py` |
| `figures/paper_figures/axis4_predictors/pa_coarse/figure_t4_gfp_only.png` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/paper_figures/axis4_predictors/xgb_coarse/figure_t4_gfp_only.png` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/paper_figures/axis6_hitcall/xgb_coarse/figure_full_gfp_only_fisher_greater.png` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/paper_figures/axis6_hitcall/pa_coarse/figure_full_gfp_only_fisher_greater.png` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/rebuttal_v2/clinical-xgb.pdf` | `paper/build/generators/build_allsettings_figures.py` |
| `figures/rebuttal_v2/clinical-pa.pdf` | `paper/build/generators/build_allsettings_figures.py` |
| `figures/rebuttal_v2/table2auc-xgb-main.tex` | `paper/build/generators/build_main_tables.py, layout_tables.py` |
| `figures/rebuttal_v2/table1-profile-main.tex` | `paper/build/generators/build_table1_profile.py, build_main_tables.py, layout_tables.py` |
| `figures/paper_figures/axis8_combined/combined_xgb_pa_t4_gfp_only.tex` | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/rebuttal_v2/channel-attribution-data.csv` | `paper/items/build_paper_items.py (#28 item `channel-attribution-data`)` |
| `figures/rebuttal_v2/supp-lacoste-all.tex` | `paper/build/generators/build_main_tables.py` |
| `figures/rebuttal_v2/supp-lacoste.csv` | `paper/items/build_paper_items.py (#28 item `supp-lacoste`)` |
