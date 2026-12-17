# Rebuttal G (#9): trivial baselines and a natural-image encoder

**Historical study.** The [archived inputs](../configs/rebuttal_g/README.md) use the original
experiment layout. For new runs, use the [reproduction guide](reproduce.md).

**Reviewer question.** sdcK Q2, baselines part. How much is possible trivially (intensity only, cell count), and how far does a general natural-image foundation model (DINOv3) get?

**Protocol.** Everything is scored under protocol T4 v2 (`docs/protocol_v2.md`, #18) and compared with the 9 released settings re-scored under v2:
- **XGB:** #18 `runs/issue-18/scoring/v2-attempt-001`.
- **PA, HPA:** run 002, with PA re-called under the Šidák rule.

Every new setting goes into one combined `22_report_clinical.py` report per task, with the 9 reference settings. These reports reproduce #18's v2 hit calls for the 9 settings exactly, and adding the new settings does not change the shared allele support.

## Settings

### `intensity_only`: GFP / Morph / ALL
- **Features:**
  - `Cells_Intensity_MeanIntensity_{GFP,DNA,AGP,Mito}`.
  - GFP = the GFP column; Morph = DNA, AGP and Mito; ALL = all four.
- **Source:**
  - The released CellProfiler features no longer contain these columns (feature selection removed them), so the `intensity_only` route in `channels.py` cannot run on the release.
  - The values come from the plan 6b intensity tables, which use the same plate-RobustMAD normalization as the release. The plan 6b gate found max_abs_diff 0 against the released cells.
  - They are joined onto the released metadata on Plate/well/ImageNumber/ObjectNumber, with 100% coverage.
  - The released `Metadata_*` columns are kept. The plan 6b rebuild relabels `Metadata_gene_allele` values, and those labels are not used.
  - Nothing is re-normalized (`analyses/baselines/make_baseline_payloads.py`).
- **Caveat:** GFP has a single feature. Its PA/HPA cosine reduces to sign agreement with massive ties, so its PA/HPA values are not interpretable and are shown as n/a. XGB on a single feature is well defined.

### `cell_count`: SITE (form a)
- **Feature:** the number of released post-QC cells in the cell's imaging site (Plate, ImageNumber). It is the raw count, broadcast to every cell of that site.
- **Scoring:** XGB only. PA/HPA are not run, because cosine on a single positive scalar is constant.

### `cell_count_abundance`: WELL (form b)
- **Code:** `prot_loc_benchmark/benchmark/abundance.py` and `analyses/baselines/score_abundance.py`.
- **Score:**
  - On the T4 plates: |log2(variant cells per well / reference cells per well)|, with the reference being the same gene's `disease_wt` on the same T4 plate.
  - Averaged over T4 plates, one per platemap.
  - Eligibility mirrors XGB pair construction: at least 50 cells per allele and per reference in the batch.
- **Null and calls:**
  - Null: |log2(n_w1 / n_w2)| for every pair of wells of the same NC/PC control allele on the same T4 plate, mirroring the XGB control classifiers.
  - Threshold: per-batch nearest-rank p95, the XGB method.
  - Hit: score > threshold. The v2 Šidák and strict rules apply through the shared report code.
- **Shared-report scale:** the scores are passed to the shared report code as s/(1+s), which is strictly monotone, so thresholds, hit calls and rank tests are unchanged. The table shows the raw median |log2|.
- **Well floor:** the release removed wells with fewer than 20 cells before its later cell-level QC, so some retained wells have 18–19 cells. No extra floor is applied. A variant whose T4 well fell under the floor has no score: the strongest toxicity phenotypes are censored, not called.

### `dino_vits16`: GFP / ALL (frozen DINOv3 ViT-S/16)
- **Model:**
  - `timm/vit_small_patch16_dinov3.lvd1689m`, HF revision `3bf4720a82ec2066db88137180ff1f83a675cef0`.
  - `model.safetensors` sha256 `2a1ec16ae28ffa07bc0ead0241ee7df9fc26451fe6f9f839b7b3afa0a906b040`.
  - 21.59M parameters, 384-d CLS (`global_pool='token'`, after the final norm).
  - timm 1.0.26, torch 2.4.1 (subcell pixi env).
- **Size choice:** we checked the learned image encoders from their weights and configs.

  | Encoder | Architecture | Parameters | Output dimension |
  |---|---|---|---|
  | SubCell ViT / MAE (frozen RBG and fine-tuned) | ViT-B/16 at 448 px | 87.0–87.2M | 1,536 |
  | MorphEm (`vit`) | ViT-S/16 at 224 px, 1-channel input | 21.5M (counted from its HF config: embed 384, depth 12, 6 heads) | 384 per channel, bag of channels |
  | Cytoself | two EfficientNet encoders | 3.6M (plus 104M FC classification heads; 108.8M total) | 714 |

  - ViT-S/16 is the primary DINO. It matches MorphEm exactly in architecture, size, input size and the per-channel CLS protocol, so DINO vs MorphEm isolates natural-image vs microscopy pretraining.
  - DINOv3 ViT-B/16 (`timm/vit_base_patch16_dinov3.lvd1689m`, revision `c6a5fb7d12bbd3cf3b0079253141c3332aaed7da`, sha256 `1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332`, 85.6M, 768-d, 3,072 features) matches SubCell's size. It is scored as `dino_vitb16` with the identical transform.
  - DINOv3 was available through timm and was not gated, so DINOv2 was not needed.
- **Input and preprocessing:**
  - Input: the 128×128 uint16 single-cell crops of the September SubCell export (`subcell-training/.../crops`), one channel at a time.
  - Transform: per-crop max scaling to [0, 1] → replicate to 3 channels → bilinear resize to 224 → ImageNet mean/std. fp32, TF32 off.
  - Embeddings are concatenated to `dino_{gfp,dna,agp,mito}_*`; GFP is the `dino_gfp_*` subset.
  - The cells are the released CellProfiler cells (inner join on Plate/well/ImageNumber/ObjectNumber; the crop export holds a few hundred extra cells per batch).
  - Raw embeddings go through `06_preprocess_profiles.py`'s deep-embedding route: well floor, RobustMAD per plate, zero-std drop, clip, decorrelation and control annotation. All 1,536 features survive.
- **Extractor:** `pipeline/08e_extract_dino_embeddings.py`, modelled on `08b` and reusing its `build_cell_index` and `join_with_features`. A CPU pilot reproduced a hand-computed reference embedding exactly.

## Results
The combined v2 reports with the 9 reference settings and every baseline setting are released in `$MISLOCUS_DATA/results/reports/main` and built into the paper tables via `make paper`.

**Report checks**
- For the 9 settings the reports reproduce #18's v2 calls and gene-bootstrap CIs exactly.
- Adding the baselines leaves the shared support unchanged (892 XGB / 912 PA complete pairs).

**Hit rate does not separate trivial from learned representations.**
- **XGB:** intensity-only Morph/ALL/GFP have 24–27% Šidák hits, above four reference settings (SubCell portable ViT/MAE, MorphEm ALL, CellProfiler GFP).
- **PA:** intensity-only ALL has the highest hit rate of any setting (37%).
- Their control hit rates match the other settings'.

**Clinical and label agreement does separate them.**
- Cell count (both forms) and multi-channel intensity are at chance on ClinVar and L0_author.
- GFP mean intensity (XGB) carries real signal: ClinVar within-gene 0.64 (p = 0.007), L0 0.79, 8/9 positives.
- On pooled ClinVar and L0 AUROC, every learned image setting (SubCell, MorphEm, Cytoself, DINO) is strictly above every trivial baseline in both tasks.
- On XGB within-gene ClinVar, GFP intensity ties DINO ViT-B ALL (0.644).

**DINOv3 matches MorphEm.**
- DINOv3 GFP (ViT-S or ViT-B) performs about like MorphEm GFP, the microscopy-DINO ViT-S, on hit rate, ClinVar, L0 and HPA.
- Model size makes little difference (ViT-B ≈ ViT-S).
- SubCell stays ahead on HPA (8/21 locations significant vs 4–5/21) and L0 AUROC, mostly within the CIs.

## Licence
DINOv3 weights are under the DINOv3 License (custom, August 2025; `LICENSE.md` in the HF repository). **Publications using these results must acknowledge DINOv3 as the licence requires.** The user accepted this. DINOv2 (Apache-2.0) was not used.

## Deviations and run notes
- **HPA execution.** The bounded CPU supervisor's 512-task limit kills copairs HPA, which spawns `os.cpu_count()` threads. The HPA steps therefore ran with the planned commands, pinned with `taskset` and the run-002 thread settings. The run log records this.
- **DataLoader transport.** 08e's DataLoader workers return plain numpy batches. Torch tensor sharing binds AF_UNIX sockets in TMPDIR, which fails under the supervisors' long per-job TMPDIR. Embeddings are unchanged.
- **Extraction supervisor.** It is a bounded copy with wider caps (16 CPUs, 128 GiB, 4 h, 24 GiB GPU).
- **Other users' GPU processes.** The GPU supervisor copies log processes of other UIDs and continue. This is a scheduling change with no effect on values.
