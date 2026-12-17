# MisLocus benchmark tracks

Issue #10 (reviewer sdcK W1). MisLocus poses one task, **paired mislocalization
detection**: given single-cell images of a reference protein (WT) and one of its
missense variants, imaged on the same plate, decide whether the variant's
subcellular distribution differs from the reference's beyond the variation between
matched control pairs. A submission is a **representation**: per-cell features for
every released cell. The evaluator is fixed, so a submission does not ship its own
classifier.

The three tracks below share data, evaluator and metrics. They differ in what may be
used for training and which alleles are scored. Every number on a leaderboard
states its protocol (`v1` = `configs/analysis/settings.json`, run 002;
`v2` = `configs/analysis/settings-v2.json`, issue #18). **v2 is the leaderboard
protocol.** v1 is kept as a sensitivity analysis.

**Historical design record.** The issue numbers, branch names and TBD entries below describe
the planning stage. For released results, use the dataset's `results/paper_results.parquet`
and reports. For current commands and supported inputs, see [reproduction](reproduce.md)
and the [configuration index](../configs/README.md).

## Shared definitions

**Inputs.**
- Released single-cell features, already cleaned. Evaluators must **not**
  re-normalize them.
  - The [input manifest](../configs/analysis/inputs.json) pins the public dataset revision.
  - Six batches (B7, B8, B13–B16).
  - Each plate map has replicate plates T1–T4.
  - Identity columns as in `docs/dataset_bundle.md`.
- A submission provides one feature table per batch, keyed by the released cell
  identity. It declares:
  - its channels (`GFP`, `ALL`, or `EMBED` for a multi-channel embedding);
  - its pretraining data;
  - whether any MisLocus images or labels were used in training (the exposure table, #3).

**Evaluator.** Unchanged from the paper. Code: `21_evaluate_features.py`, `22_report_clinical.py`.
- **XGB.** Per allele, an XGBoost classifier separates reference from variant cells.
  - It trains on the experimental training plates and tests on T4.
  - The allele's score is the T4 AUROC, averaged over eligible folds.
- **PA.** Phenotypic activity: per-allele normalized mAP of variant vs reference wells
  (copairs), against leave-one-well-out controls.
- **Calibration.** NC/PC control pairs go through the same pipeline. Their per-batch
  score distribution sets the hit threshold:
  - XGB: nearest-rank on the control AUROCs;
  - PA: linear quantile, plus the per-batch BH gate.
- **HPA retrieval.** A localization reference task on the WT profiles only. It is
  reported next to detection and is not part of the detection score (see the
  ranking comparison below).

**Metrics (reporting order is fixed; score metrics come first).**
1. XGB AUROC: the pooled median over alleles, and the gene-macro mean with a
   gene-bootstrap 95% CI (#8).
2. PA normalized mAP: pooled median and gene-macro mean, with CIs.
3. Calibrated hit rates:
   - v2 **Šidák any-batch rule** (per-batch percentile 0.95^(1/k)) on
     `any_available` and `complete_pair_any`;
   - the **strict** rule (p95 in every retained batch) on `complete_pair_all`;
   - each reported pooled and gene-macro.
4. Control false-positive rate: the fraction of control units called hits under
   the same rule. It must be reported. At ≈5% it is calibrated by construction; a
   value far from 5% invalidates the hit rates.
5. Clinical and label agreement (ClinVar P/LP vs B/LB; the authors' L0 labels):
   pooled and within-gene, with labels permuted within genes.

Hit rates are threshold-dependent: a representation whose *controls* separate
poorly gets a low threshold, and that can raise its hit rate without the
representation being more discriminative (see the plan 3 example in
`docs/rebuttal/positioning.md`). This is why score metrics are primary.

**Required reporting for every submission (all tracks).**
- Settings file and its protocol label (v1/v2), the code commit, and input sha256s.
- The exposure-table row (pretraining corpus, MisLocus images seen, supervision,
  plates, channels).
- Metrics 1–5 with CIs; ranks with bootstrap rank intervals.
- **The intensity-only baseline (#9), scored in the same run.** A result is valid
  only next to it (see Track 3).
- Representations trained on MisLocus data are listed in a separate table from
  frozen ones (#3).

---

## Track 1: plate-held-out (current setup)

| item | specification |
|---|---|
| Question | Does the representation separate variant from reference cells on a held-out replicate plate, beyond control-pair variation? |
| Inputs | All released cells of all scored alleles and controls, in 6 batches. |
| Splits (config) | `configs/analysis/settings-v2.json`. Test plate T4. A T4 fold trains on **≥2 of the 3** experimental plates T1–T3, each replicate at most once. Fold minimums: ≥50 train cells, ≥10 test cells, both classes, fold ratio ≤100. |
| Eligibility | Classifier training imbalance **≤5:1**. Per allele, the mean AUROC over eligible T4 classifiers; 2-plate and 3-plate folds weighted equally. |
| Controls | NC/PC control classifiers pass **the same fold rule, minimums and imbalance cap as variants**, with no available-plate exceptions. `controls.parquet` is exactly the calibration population. |
| Hit rule | Šidák any-batch rule for `any_available` and `complete_pair_any`; strict all-batch rule for `complete_pair_all`. |
| Allowed training data | Any external data. MisLocus T1–T3 images and allele identities **are allowed but must be declared**; T4 must never be used. Models trained on MisLocus alleles (fine-tuned SubCell, cytoself) are ranked in a separate "adapted" table. |
| Metrics and calibration | As above. Control FPR ≈ 5% by construction (#6). |
| Baselines | 9 settings of the paper (below), plus the intensity-only and cell-count baselines (#9, **TBD**) and DINOv3 (#9, **TBD**). |
| Failing baselines | **CellProfiler on PA**: median normalized mAP ≈ 0.01–0.02, with hit rates of 3–4% at a ≈5% control rate (v1), so effectively at the null. On XGB the same features have the *highest* median AUROC, which shows the two evaluators disagree on hand-crafted features. **cytoself** is last or nearly last on XGB AUROC and HPA. The intensity-only baseline is the reference floor (**TBD**). |

### Track 1 leaderboard

**Protocol v2 (leaderboard protocol; #18 run `v2-attempt-001`, reports `v2-001`).**
- Cohort `complete_pair_any`: 892 XGB alleles / 109 genes; 912 PA alleles / 112 genes.
- PA and HPA reuse run 002 scores; PA hits are re-called under Šidák.
- Values are estimates with 95% paired-gene-bootstrap CIs (B=2000), from
  `runs/issue-10/v2/rank-comparison/results.md`.
- Gene-macro values reproduce #18's `tables-gene-balanced` exactly (max |Δ| < 1e-15).

| setting (v2) | exposure | XGB median AUROC | XGB gene-macro AUROC | PA median mAP | PA gene-macro mAP | XGB hits Šidák | XGB hits strict | PA hits Šidák | PA hits strict | HPA (ref.) |
|---|---|---|---|---|---|---|---|---|---|---|
| SubCell ViT fine-tuned 4ch | adapted | 0.817 [0.790, 0.861] | 0.805 [0.784, 0.828] | 0.412 [0.214, 0.528] | 0.289 [0.213, 0.363] | 0.340 [0.261, 0.445] | 0.215 [0.151, 0.304] | 0.289 [0.226, 0.366] | 0.193 [0.134, 0.275] | 0.079 [0.059, 0.106] |
| SubCell MAE fine-tuned 4ch | adapted | 0.810 [0.778, 0.855] | 0.795 [0.774, 0.818] | 0.415 [0.211, 0.489] | 0.303 [0.234, 0.371] | 0.378 [0.302, 0.479] | 0.219 [0.151, 0.310] | 0.305 [0.236, 0.392] | 0.186 [0.123, 0.274] | 0.078 [0.060, 0.104] |
| cytoself | adapted | 0.674 [0.649, 0.715] | 0.695 [0.672, 0.718] | 0.109 [−0.020, 0.200] | 0.051 [−0.010, 0.112] | 0.409 [0.316, 0.536] | 0.234 [0.152, 0.349] | 0.164 [0.123, 0.206] | 0.048 [0.026, 0.073] | 0.034 [0.023, 0.049] |
| CellProfiler ALL | frozen | 0.826 [0.790, 0.860] | 0.763 [0.740, 0.788] | 0.013 [−0.086, 0.089] | −0.052 [−0.088, −0.016] | 0.381 [0.309, 0.472] | 0.185 [0.130, 0.263] | 0.030 [0.004, 0.080] | 0.003 [0.000, 0.008] | 0.042 [0.031, 0.056] |
| CellProfiler GFP | frozen | 0.812 [0.776, 0.856] | 0.785 [0.761, 0.809] | 0.024 [−0.073, 0.066] | −0.002 [−0.039, 0.037] | 0.224 [0.166, 0.295] | 0.118 [0.093, 0.156] | 0.038 [0.011, 0.089] | 0.013 [0.002, 0.033] | 0.061 [0.041, 0.085] |
| MorphEm ALL | frozen | 0.738 [0.710, 0.798] | 0.759 [0.737, 0.782] | 0.169 [0.062, 0.214] | 0.124 [0.061, 0.189] | 0.191 [0.122, 0.285] | 0.113 [0.064, 0.195] | 0.137 [0.069, 0.236] | 0.072 [0.035, 0.137] | 0.051 [0.038, 0.070] |
| SubCell ViT frozen 3ch | frozen | 0.725 [0.703, 0.760] | 0.740 [0.718, 0.762] | 0.292 [0.124, 0.416] | 0.187 [0.117, 0.257] | 0.192 [0.124, 0.285] | 0.164 [0.107, 0.247] | 0.287 [0.215, 0.352] | 0.143 [0.099, 0.203] | 0.063 [0.046, 0.083] |
| SubCell MAE frozen 3ch | frozen | 0.718 [0.701, 0.756] | 0.741 [0.719, 0.764] | 0.298 [0.115, 0.393] | 0.234 [0.166, 0.301] | 0.228 [0.150, 0.331] | 0.169 [0.110, 0.256] | 0.287 [0.223, 0.367] | 0.154 [0.101, 0.229] | 0.063 [0.047, 0.083] |
| MorphEm GFP | frozen | 0.664 [0.630, 0.732] | 0.728 [0.703, 0.753] | 0.232 [0.175, 0.330] | 0.290 [0.228, 0.355] | 0.345 [0.238, 0.479] | 0.250 [0.166, 0.371] | 0.263 [0.172, 0.387] | 0.162 [0.099, 0.257] | 0.053 [0.040, 0.070] |
| intensity-only (#9) | none | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| cell-count (#9) | none | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| DINOv3 (#9) | none | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

The control false-positive rates for the v2 XGB hits are reported by #18
(`reports/v2-001`) and must accompany this table.

**Protocol v1 (sensitivity; run 002, with Šidák hits re-called by #6).**
- Cohort `complete_pair_any`: 680 XGB alleles / 95 genes; 912 PA alleles / 112 genes.
- Source: `runs/issue-10/v1/rank-comparison/results.md`.

| setting (v1) | exposure | XGB median AUROC | XGB gene-macro AUROC | PA median mAP | PA gene-macro mAP | XGB hits Šidák | XGB hits strict | PA hits Šidák | PA hits strict | HPA (ref.) |
|---|---|---|---|---|---|---|---|---|---|---|
| SubCell ViT fine-tuned 4ch | adapted | 0.820 [0.790, 0.859] | 0.802 [0.779, 0.825] | 0.412 [0.214, 0.528] | 0.289 [0.213, 0.363] | 0.229 [0.150, 0.324] | 0.169 [0.099, 0.254] | 0.289 [0.226, 0.366] | 0.193 [0.134, 0.275] | 0.079 [0.059, 0.106] |
| SubCell MAE fine-tuned 4ch | adapted | 0.813 [0.779, 0.854] | 0.793 [0.769, 0.816] | 0.415 [0.211, 0.489] | 0.303 [0.234, 0.371] | 0.244 [0.161, 0.343] | 0.179 [0.109, 0.267] | 0.305 [0.236, 0.392] | 0.186 [0.123, 0.274] | 0.078 [0.060, 0.104] |
| cytoself | adapted | 0.683 [0.646, 0.717] | 0.690 [0.666, 0.715] | 0.109 [-0.020, 0.200] | 0.051 [-0.010, 0.112] | 0.321 [0.210, 0.461] | 0.226 [0.139, 0.337] | 0.164 [0.123, 0.206] | 0.048 [0.026, 0.073] | 0.034 [0.023, 0.049] |
| CellProfiler ALL | frozen | 0.821 [0.781, 0.863] | 0.765 [0.740, 0.789] | 0.013 [-0.086, 0.089] | −0.052 [−0.088, −0.016] | 0.228 [0.140, 0.338] | 0.109 [0.055, 0.175] | 0.030 [0.004, 0.080] | 0.003 [0.000, 0.008] | 0.042 [0.031, 0.056] |
| CellProfiler GFP | frozen | 0.814 [0.771, 0.865] | 0.782 [0.755, 0.808] | 0.024 [-0.073, 0.066] | −0.002 [−0.039, 0.037] | 0.132 [0.075, 0.208] | 0.062 [0.037, 0.096] | 0.038 [0.011, 0.089] | 0.013 [0.002, 0.033] | 0.061 [0.041, 0.085] |
| MorphEm ALL | frozen | 0.742 [0.704, 0.798] | 0.755 [0.731, 0.779] | 0.169 [0.062, 0.214] | 0.124 [0.061, 0.189] | 0.143 [0.072, 0.234] | 0.103 [0.044, 0.188] | 0.137 [0.069, 0.236] | 0.072 [0.035, 0.137] | 0.051 [0.038, 0.070] |
| SubCell ViT frozen 3ch | frozen | 0.726 [0.699, 0.760] | 0.735 [0.711, 0.758] | 0.292 [0.124, 0.416] | 0.187 [0.117, 0.257] | 0.156 [0.084, 0.248] | 0.126 [0.066, 0.206] | 0.287 [0.215, 0.352] | 0.143 [0.099, 0.203] | 0.063 [0.046, 0.083] |
| SubCell MAE frozen 3ch | frozen | 0.719 [0.697, 0.755] | 0.738 [0.715, 0.762] | 0.298 [0.115, 0.393] | 0.234 [0.166, 0.301] | 0.193 [0.114, 0.293] | 0.132 [0.070, 0.213] | 0.287 [0.223, 0.367] | 0.154 [0.101, 0.229] | 0.063 [0.047, 0.083] |
| MorphEm GFP | frozen | 0.667 [0.631, 0.737] | 0.724 [0.698, 0.750] | 0.232 [0.175, 0.330] | 0.290 [0.228, 0.355] | 0.287 [0.184, 0.414] | 0.228 [0.139, 0.342] | 0.263 [0.172, 0.387] | 0.162 [0.099, 0.257] | 0.053 [0.040, 0.070] |

v1 XGB gene-macro values reproduce the #8 tables exactly (max |Δ| < 1e-15).

Notes for both tables:
- Hit rates are pooled fractions.
- The "adapted" rows saw MisLocus T1–T2 allele labels (#3).
- v2 XGB hit rates are higher than v1 for every setting (e.g. fine-tuned ViT Šidák 0.229 → 0.340); see #18 for the cause.

---

## Track 2: held-out gene

| item | specification |
|---|---|
| Question | Does detection generalize to **reference proteins never seen in training**? This is the setting relevant to new genes and variants. |
| Inputs | As in Track 1. |
| Splits (config) | `configs/rebuttal_a/holdout_genes_v1.json` on branch `rebuttal/a-heldout-genes` (issue #3; split sha256 `6eb5b45b…`). It has **24 held-out genes**, drawn as 20% per stratum (scored-variant-count bin × any ClinVar B/LB allele, seed 2026). Genes with L0_author positives are forced into the held-out set; CCM2 is forced into training. The split was declared before any held-out training. |
| Allowed training data | Anything **except** cells (reference or variant, any plate) of the held-out genes. Allele-identity supervision on training genes is allowed and must be declared. Model selection must not use held-out-gene cells. |
| Evaluation | Track 1 evaluator and protocol v2 on T4, restricted to held-out-gene alleles. Report seen-gene alleles too, as a sanity check. Compare each adapted model with (a) the same model trained with all genes and (b) frozen models on the same alleles. |
| Metrics | As in Track 1, with gene-bootstrap CIs over the 24 genes. CIs will be wide, so report ranks with rank intervals and do not over-read them. |
| Baselines | Frozen encoders are unaffected by the split (they never saw MisLocus): SubCell frozen, MorphEm, CellProfiler, DINOv3, intensity-only. Fine-tuned SubCell retrained without held-out genes (#3, **TBD**); cytoself retrained if compute allows (**TBD**). |
| Failing baselines | **TBD.** If the fine-tuned advantage collapses on held-out genes, then fine-tuning on seen alleles is itself the failing baseline for this track. |
| Leaderboard | **TBD** (#3 is running). Frozen settings can be filled from Track 1 restricted to the 24 genes. |

---

## Track 3: confound-controlled

| item | specification |
|---|---|
| Question | Is the detected difference **localization** rather than expression level, cell size or cell count? |
| Inputs | As in Track 1, plus the CellProfiler intensity/size columns, which are used only to *select* cells (never as features of a submission). |
| Splits (config) | Track 1 splits, plus intensity matching from #4 plan 6b (PR #17): `configs/rebuttal_b/intensity-matching.json`. **Primary `gfp`:** plate-normalized `Cells_Intensity_MeanIntensity_GFP`, joint quantile-overlap cascade 25–75% then 10–90%, `min_cells` 20, `max_ratio` 3. **Secondary `4ch`:** GFP/DNA/AGP/Mito joint box at 10–90%. **Cell-count control `gfp_size`:** `configs/rebuttal_b/intensity-matching-size-control.json`, which keeps the same per-unit counts drawn at random (seed 42). Matching is per fold (XGB: train and test separately) or per plate and LOO anchor (PA). Controls are matched the same way, so thresholds are recalibrated. |
| Allowed training data | As in Track 1. Training may not use the matching covariates as supervision targets. |
| Metrics and calibration | Track 1 metrics on matched cells. Report the **matched-minus-size-control difference**: it isolates intensity from cell loss. Thresholds are recomputed on matched controls. Report the threshold shift, because a falling threshold can raise hit rates (plan 6b: fine-tuned ViT 0.908 → 0.826 under `gfp`). |
| Required rule | **Every submission reports the intensity-only baseline** (#9) on the same alleles and protocol. A detection is confound-controlled only when it (a) survives `gfp` matching relative to `gfp_size`, and (b) the allele is not also detected by intensity-only at the same threshold. A leaderboard row without the intensity-only row is invalid. |
| Baselines | Intensity-only and cell-count (#9, running, **TBD**); DINOv3 (#9, **TBD**); the 9 paper settings under `gfp`, `gfp_size`, `4ch` (PR #17). |
| Failing baselines | From PR #17 (v1, `any_available`). **CellProfiler PA hits fall to ≈0 under every subsampling**, including the size control. **cytoself PA hits** fall 0.202 → 0.031 under `gfp` vs 0.088 under `gfp_size`, so they are disproportionately intensity-driven. Under `4ch`, cytoself drops from XGB rank 1 to rank 7. |
| Leaderboard | Matched XGB/PA hit fractions are in PR #17 (v1). The v2 matched rerun, the intensity-only row and the score-metric columns are **TBD**. |

---

## Open problem: difference representations

All current representations embed **single cells**. The paired comparison is done by
the evaluator (a per-allele classifier or a well-level retrieval). None of them
*learns* what makes a variant population differ from its reference. sdcK's first
property, "learning representations of the difference between a variant and its
paired reference", is open: none of the submitted settings addresses it.

A Track 1/2 submission may instead supply a **set-level scorer**
`f(reference cells, variant cells) → score`. It is calibrated against the same
control pairs and plate splits.

**Paired-difference baseline (not implemented; future work).** The intended first
baseline is a kernel two-sample statistic computed directly on frozen embeddings:
- per allele and T4 well pair, the energy distance or Gaussian-kernel MMD
  (median-heuristic bandwidth) between reference and variant cells;
- the same statistic on the NC/PC control pairs sets the per-batch threshold.

It needs no classifier training. It is not trivial in this codebase:
- it needs a new evaluator path that reads cell-level features per well pair;
- it needs control-pair calibration matching the Šidák rule, and its own regression tests.

So it is listed here rather than implemented. Its expected role is a *failing or
weak* baseline that shows how much room is left for learned difference
representations.

## Ranking comparison (why a separate benchmark)

`analyses/ranking/34_task_rank_comparison.py` (issue #10) ranks the same representations on
HPA localization retrieval and on mislocalization detection. It uses one paired
gene bootstrap. Results: `runs/issue-10/{v1,v2,grid-v1}/rank-comparison/`. A summary
is in `docs/rebuttal/positioning.md`.
