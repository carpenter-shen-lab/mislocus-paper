# Context-only (no-GFP) features

**Historical study.** The original input manifest includes six unreleased DINO ViT-B inputs.
See the [archive notes](../configs/rebuttal_m/README.md) before using these commands.

**Question.** Is the hit, clinical and expert-label signal in the protein (GFP) channel? We score the four representations with per-channel features with the GFP channel removed (DNA + AGP + Mito only), under protocol T4 v2, and compare each with its GFP-only and all-channel (ALL) versions.

SubCell and Cytoself are excluded: both need a protein-channel input, and a blank GFP channel would be out of distribution.

## Settings (declared before scoring, commit a5e4d39)

| Setting | Parent | Features (per batch) |
|---|---|---|
| `cellprofiler` / `NOGFP` | released CellProfiler ALL | ALL minus every feature whose name contains `GFP`: 743–894 of 917–1,091 |
| `vit` / `NOGFP` (MorphEm) | released MorphEm bag-of-channels | `ViT_{dna,agp,mito}_*`: 1,152 of 1,536 |
| `dino_vits16` / `NOGFP` | DINOv3 ViT-S/16 | `dino_{dna,agp,mito}_*`: 1,152 of 1,536 |
| `dino_vitb16` / `NOGFP` | DINOv3 ViT-B/16 | `dino_{dna,agp,mito}_*`: 2,304 of 3,072 |

- **Construction.** Column selection on the parent payload (`src/prot_loc_benchmark/classification/nogfp.py`, `analyses/context_only/make_nogfp_config.py`).
  - The rule is broad: a column uses GFP if `gfp` occurs anywhere in its name, in any case.
  - For CellProfiler this removes GFP intensity, location, texture, granularity and radial distribution features, plus every correlation/colocalization feature that pairs GFP with another channel (28–33 per batch). The per-batch breakdown is in `configs/rebuttal_m/nogfp-construction.json`.
  - The selection is checked to equal ALL minus the parent's declared `GFP` channel. For embeddings it is also checked to be exactly the DNA, AGP and Mito CLS blocks.
- **Same cells.** The payload is the parent's payload, unchanged, so NOGFP scores the ALL cells. The evaluators' ordered cell-ID hashes are compared after scoring (`cell-alignment-*.json`).
- **Preprocessing.** Slicing the preprocessed ALL matrix equals running the standard preprocessing on the context-only columns:
  - **CellProfiler.** 06's decorrelation is GFP-aware: separate passes within GFP and within non-GFP features. Every other step works per feature or per cell. So no non-GFP feature was dropped because of a GFP feature. Cells are held to the ALL cells.
  - **Embeddings.** 06's deep-embedding route runs on the concatenated per-channel CLS embeddings. Every step is per feature or per cell, except single-pass decorrelation, which removed nothing from ALL and therefore removes nothing from a subset.
  - **Empirical check.** Re-running 06 (steps 1–8) on the raw DINOv3 ViT-S Batch 8 embeddings with the GFP block removed reproduces the sliced NOGFP matrix exactly: same cells and order, max |diff| 0.
- **Protocol.** Everything is inherited from `configs/analysis/settings-v2.json`; only the scored settings change (`configs/rebuttal_m/settings-nogfp.json`).
  - XGB: 4 settings × 6 batches on GPU.
  - PA: copairs on CPU, Šidák re-call at reporting.
  - HPA: pooled T4 `disease_wt`, run directly under `taskset`, as in the baseline analysis.

## Reports
- **Combined reports** (`analyses/context_only/run_nogfp_reports.py`). The base is the recorded `reports/main/commands.json`: scripts 22 (per task), 32, 27 and 31 over the 22 Table 1 settings, Šidák any-rule. Every argument is kept; the four NOGFP settings are appended to the two 22 reports and the outputs move to a new directory. The four analysis scripts are byte-identical to those used for the original reports.
- **Reproduction checks.**
  - `analyses/context_only/check_reproduction.py` compares every pre-existing row of every report table with the original `reports/main`. All 26 tables match. The only differences are set-dependent columns (BH q-values and family sizes, ranks, P(top-k)) and float noise ≤ 2.3e-16.
  - `analyses/context_only/nogfp_table.py` rebuilds the Table 1 columns with the original selection logic and compares the 8 GFP/ALL rows with `table1.csv` cell by cell. All 432 non-q cells are identical. Only the BH q-columns change, because the family grows from 22 to 26 settings.
  - `analyses/context_only/check_cell_alignment.py` checks that each NOGFP evaluation scored exactly the ALL cells, with the expected feature counts. No batch fails.
- **Cohorts.**
  - Headline is all available variants: XGB 980, PA 993 alleles. This is the cohort for detection, the score metric, controls, Lacoste labels and overlap.
  - ClinVar uses complete pairs (`complete_pair_any`), as in the original Table 1.
  - The strict rule uses `complete_pair_all` (892 / 912).
- **HPA.** The gene-bootstrap CI of the mean display normalized mAP uses the original HPA procedure (2,000 draws, seed 0, genes shared across settings), so the GFP/ALL values match those in the original `supp-hpa.csv`.

## Result (protocol v2; released in `$MISLOCUS_DATA/results/reports/context`)
Context-only features (DNA + AGP + Mito) carry no detectable clinical signal and at most a trace of expert-label signal:
- **ClinVar.** Pooled AUROC is 0.47–0.55 and within-gene AUROC 0.45–0.59. No within-gene permutation p is below 0.09.
- **Lacoste L0.** Recall is 0–1 of 9 positives.
- **HPA.** Retrieval is near zero (mean 0.013–0.019) with 0 of 21 significant locations.

They do still give hits (XGB 8–27%, PA 5–7%), with control hit rates like GFP/ALL. Those hits overlap little with the GFP hits (Jaccard 0.01–0.23).
- **Caveat.** One weak trace remains. For the three embeddings under XGB, the continuous NOGFP score still ranks the 9 L0 positives above chance (AUROC 0.67–0.69, permutation p 0.03–0.04, CIs reaching down to 0.47–0.49), but at most 1 of 9 positives is called. CellProfiler NOGFP (0.47) and every PA NOGFP setting (0.43–0.47) are at chance.
