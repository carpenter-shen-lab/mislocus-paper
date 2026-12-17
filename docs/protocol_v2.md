# Protocol T4 v2 (issue #18)

T4 v2 is the primary paper protocol. It is declared in
`configs/analysis/settings-v2.json`, committed before any v2 score was computed.
The corrected T4 protocol of run 002 (`mislocus-baseline-2026-11-11-v1`,
`configs/analysis/settings.json`) stays as **v1** and is reported as a sensitivity
analysis. The [launcher](reproduce.md) defaults to T4 v2. The lower-level evaluation
and reporting scripts retain v1 defaults for regression tests.

Not changed: features (no re-normalization), PA and HPA scoring, XGB
hyperparameters, the T4 test split, and the per-batch 95th control percentile.

## Changes

### 1. Any-batch hit rule: lenient → Šidák
- **Rule.** An allele scored in k batches of a cohort is a hit if it passes the
  per-batch threshold at percentile q_k = 0.95^(1/k) of that batch's controls in
  at least one batch. k=1 gives 0.95 and k=2 gives 0.97468.
  - Native quantile methods: XGB nearest-rank on control AUROCs; PA linear on
    normalized leave-one-well-out scores.
  - PA's per-batch BH gate (q < 0.05) is unchanged.
- **Cohorts.** It applies to `any_available` and `complete_pair_any`.
  `complete_pair_all` (the strict rule: p95 in every retained batch of the
  complete pairs) is kept as an output and a sensitivity analysis.
- **v1 option.** `any_rule=lenient` keeps the original rule (p95, any batch).
- **Motivation (#6).** Under the lenient rule, 8–12% of control units followed
  through both batches are hits. Under Šidák the rate is 3–7%, and all 9 author
  positives (#5) remain in the cohort.
- **Code.**
  - `benchmark.hits.hit_cohorts(..., any_rule='sidak', controls=...)`
  - `22_report_clinical.py --any-rule sidak` reads the bound `controls.parquet`
    of each completed evaluation.

### 2. XGB eligibility
- **Imbalance cap.** The aggregation imbalance cap is ≤5:1 (was 3:1).
- **Training plates.** A T4 fold trains on at least 2 of the 3 experimental
  training plates T1–T3 (v1 required all three). The test plate is T4, as before.
- **Fold formation.**
  - Folds are leave-one-plate-out within a platemap, as in v1.
  - The T4 fold of a platemap is kept when its training plates are all T1/T2/T3
    plates, each replicate appears at most once, and at least two of T1/T2/T3
    are present.
  - When only 2 of T1–T3 exist (for example, B8 platemaps without a T2 plate),
    the fold trains on those two plates. No plate is substituted or duplicated.
  - Fold IDs are assigned before filtering, so the 3-plate folds keep their v1
    IDs.
  - The fold minimums are unchanged: ≥50 training cells, ≥10 test cells, both
    classes, and a fold class ratio ≤100.
- **Aggregation per allele (unchanged).**
  - A variant's score in a batch is the mean AUROC over all of its eligible T4
    classifiers, with a minimum of 1. An allele has one T4 fold per platemap
    that carries it.
  - 2-plate and 3-plate folds are weighted equally. A classifier is eligible if
    its training imbalance is ≤5 and its AUROC is finite.
- **Motivation (#5).** 250 alleles lack complete pairs. The filter simulation
  gives 681 → 895 complete pairs (SubCell fine-tuned MAE) and keeps all 9 author
  positives.
- **Code.**
  - `classification.cv.generate_folds(..., train_plate_rule='at_least_two_of_three')`
  - `workflows.evaluations.score_xgb(..., train_plate_rule=, max_imbalance=, control_eligibility=)`
  - `21_evaluate_features.py --train-plate-rule/--max-imbalance/--control-eligibility`

### 3. Controls filtered like variants
- **Rule.** The NC/PC control classifiers that set the per-batch thresholds pass
  the same eligibility filters as variant classifiers:
  - the same T4 fold rule (2 of 3);
  - the same fold minimums;
  - the same aggregation imbalance cap (≤5).
- **No exceptions.** v2 has no available-plate exceptions. In v1, five B8
  settings trained controls on any available non-T4 plates. In v2 every control
  uses the variant fold rule.
- **Calibration population.** `controls.parquet` holds exactly the calibration
  population (the eligible controls). `classifier-metrics.parquet` keeps every
  trained classifier, and the dropped controls are listed in
  `excluded-candidates.json`.
- **Motivation (#6).** In v1 the imbalance cap is applied to variants but not to
  controls. Imbalanced control classifiers have high AUROCs and inflate the
  thresholds, most of all for CellProfiler-ALL. Filtering them changes
  CellProfiler-ALL's rank.
- **Code.** `score_xgb(..., control_eligibility='same_as_variants')`

### 4. Reporting
- **Gene-balanced values.** Gene-balanced (macro) values with gene-bootstrap 95%
  CIs are shown next to the pooled values (#8, PR #15).
  - `pipeline/reports/27_gene_balanced_tables.py`
  - Paper tables and figures are built from these reports by `paper/make_paper.py` (`paper/items/` and `paper/build/`).
- **Within-gene tests.** ClinVar and predictor agreement are also tested within
  gene, with labels permuted within each gene.
- **Order.** Score metrics come first (XGB AUROC, PA normalized mAP, HPA). Hit
  rates come second.
- **Launcher.** These steps are optional launcher steps (`reporting.gene_balanced`
  in the settings). v1 settings do not plan them.

### 5. Labels
- Lacoste agreement uses the authors' Table S1 calls (tier `L0_author`):
  - file: `runs/issue-5/labels-frozen-2026-11-10-v2/localization_labels.csv`
  - sha256: `1bf651ff…`
  - script: `31_localization_label_metrics.py` (PR #11)

## Reuse
- **XGB only is re-scored:** 9 settings × 6 batches.
- **PA and HPA are reused from run 002**, read-only. Changes 2–3 do not touch PA,
  and change 1 is post-processing. The PA reports are re-called under the Šidák
  rule from run 002's PA scores and controls.

## Regression gate
- **Scoring.** With v1 settings (all switches at their defaults), re-scoring
  representative XGB jobs must reproduce run 002's `scores.parquet` and
  `controls.parquet` and the `evaluation.json` details. The run 002 report (D1/D2)
  documents two allowed deviations:
  - fold-ID relabels (fixed by #13);
  - last-digit `auroc_std` differences.
- **Reporting.** Re-reporting run 002 with `any_rule=lenient` must reproduce its
  hit-rate tables exactly.

## Execution notes
These notes cover scheduling and robustness only. They change no value, and the
re-run jobs use the same code and inputs.

- **Runner.** The v2 XGB run (`runs/issue-18/scoring/v2-attempt-001`) uses
  `analyses/channel_ablations/run_steps_parallel.py`. It has one GPU slot on each of
  three GPUs and private locks.
- **Supervisor change (2026-11-11).** Eight jobs were aborted with
  `GPU_process_ownership_unresolved`. Another host user had started short
  (about 2 min, about 650 MiB) unrelated jobs on the same devices. The bounded
  GPU supervisor used on the internal analysis host was updated so that:
  - **Running:** GPU processes owned by **another UID** are logged in the
    supervisor result under `foreign_gpu_processes` (pid, user, MiB, timestamps)
    and the job keeps running.
  - **Still fatal:**
    - an unknown GPU process owned by our UID;
    - our job's own GPU memory above 8 GiB;
    - total device memory above 12 GiB (8 GiB plus 4 GiB tolerated for others).
  - **Pre-launch idle check:** other-UID processes holding less than 4 GiB in
    total are ignored. The device must otherwise use ≤1 GiB, and no process of
    our UID may be present.
  - **Owner lookup:** the owner comes from `/proc/<pid>` (with a fallback to `ps`).
- **Resume.** The aborted jobs were re-run by resuming the runner. It skips
  completed steps and moves incomplete outputs aside.
