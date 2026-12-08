# Paper assets and their builders

All **28** manifest entries (**25** manuscript assets + **3** verification intermediates) are written by `pixi run paper` (`paper/make_paper.py`) into `build/paper/` and checked byte-for-byte against `paper/MANIFEST.json` (and against `$MISLOCUS_PAPER` when `MISLOCUS_PAPER` is set).

| Asset (`build/paper/` & manuscript) | Build output (`build_name`) | Builder |
|---|---|---|
| `figures/main/fig1_mislocus_overview.png` | — (static) | static (`paper/static/`): hand-made overview figure, pinned sha256 |
| `figures/main/fig2_hpa_localization.pdf` | `hpa-main.pdf` | `paper/build/generators/build_hpa_main.py` |
| `figures/appendix/fig3_platemap_B13A7A8P1_R1.png` | — (static) | static (`paper/static/`): submitted version (preprint 485e2a4), pinned sha256 |
| `figures/appendix/fig4a_control_null_xgb_cellprofiler.pdf` | `controls-xgb-cellprofiler.pdf` | `paper/items/build_paper_items.py` (#28 item `controls-xgb-cellprofiler`) |
| `figures/appendix/fig4b_control_null_xgb_subcell.pdf` | `controls-xgb-subcell_portable_rbg_mae.pdf` | `paper/items/build_paper_items.py` (#28 item `controls-xgb-subcell_portable_rbg_mae`) |
| `figures/appendix/fig4c_control_null_pa_cellprofiler.pdf` | `controls-pa-cellprofiler.pdf` | `paper/items/build_paper_items.py` (#28 item `controls-pa-cellprofiler`) |
| `figures/appendix/fig4d_control_null_pa_subcell.pdf` | `controls-pa-subcell_portable_rbg_mae.pdf` | `paper/items/build_paper_items.py` (#28 item `controls-pa-subcell_portable_rbg_mae`) |
| `figures/appendix/fig5a_shap_cellprofiler_gfp.pdf` | `shap-GFP.pdf` | `paper/items/build_paper_items.py` (#28 item `shap-GFP`) |
| `figures/appendix/fig5b_shap_cellprofiler_all.pdf` | `shap-ALL.pdf` | `paper/items/build_paper_items.py` (#28 item `shap-ALL`) |
| `figures/appendix/fig6a_score_correlation_xgb.pdf` | `correlation-xgb.pdf` | `paper/build/generators/build_allsettings_figures.py` |
| `figures/appendix/fig6b_score_correlation_pa.pdf` | `correlation-pa.pdf` | `paper/build/generators/build_allsettings_figures.py` |
| `figures/appendix/fig7_topk_retrieval.pdf` | `topk-nested.pdf` | `paper/build/generators/plot_topk_floored.py` |
| `figures/appendix/fig8a_clinvar_scores_xgb.pdf` | `clinical-xgb.pdf` | `paper/build/generators/build_allsettings_figures.py` |
| `figures/appendix/fig8b_clinvar_scores_pa.pdf` | `clinical-pa.pdf` | `paper/build/generators/build_allsettings_figures.py` |
| `figures/appendix/fig9_expert_paired_cells.pdf` | `paired-cells.pdf` | `released paper run (results/analyses/paired-cells/paper; analyses/paired_cells/33_paired_cell_panels.py --paper)` |
| `figures/appendix/fig10_blinded_scoring_examples.pdf` | — (static) | static (`paper/static/`): its builder needs the individual blinded-rater answers (not released); pinned sha256 |
| `tables/tab1_detection_profile_main.tex` | `table1-profile-main.tex` | `paper/build/generators/build_table1_profile.py`, `build_main_tables.py`, `layout_tables.py` |
| `tables/tab2_clinical_predictors_xgb_main.tex` | `table2auc-xgb-main.tex` | `paper/build/generators/build_main_tables.py`, `layout_tables.py` |
| `tables/app_tab5_hits_and_scores_all.tex` | `hits-screening.tex` | `paper/build/hits_tables.py` |
| `tables/app_tab6_hit_rule_sensitivity.tex` | `supp-submitted-revised.tex` | `paper/build/generators/build_table_38.py` |
| `tables/app_tab7a_clinical_predictors_xgb_all.tex` | `table2auc-xgb-all.tex` | `paper/build/predictor_tables.py`, `layout_tables.py` |
| `tables/app_tab7b_clinical_predictors_pa_all.tex` | `table2auc-pa-all.tex` | `paper/build/predictor_tables.py`, `layout_tables.py` |
| `tables/app_tab8_hpa_localization_all.tex` | `supp-hpa.tex` | `paper/items/build_paper_items.py` (`supp-hpa`) + `paper/build/extend_channel_grid.py` |
| `tables/app_tab12_intensity_controls.tex` | `supp-track3.tex` | `paper/items/build_paper_items.py` + `generators/clip_pa_track3.py` + `track3_rows.py` |
| `tables/app_tab15_heldout_genes_profile.tex` | `heldout-profile.tex` | `paper/build/generators/heldout_profile.py` (majority labels) |
| `intermediates/channel-attribution-data.csv` | `channel-attribution-data.csv` | `paper/items/build_paper_items.py` (#28 item `channel-attribution-data`) |
| `intermediates/supp-lacoste-all.tex` | `supp-lacoste-all.tex` | `paper/build/generators/build_main_tables.py` |
| `intermediates/supp-lacoste.csv` | `supp-lacoste.csv` | `paper/items/build_paper_items.py` (#28 item `supp-lacoste`) |
