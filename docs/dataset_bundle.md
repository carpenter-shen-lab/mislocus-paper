# Dataset bundle

The unified MisLocus dataset bundle is hosted on Hugging Face Hub at
[`carpenter-shen-lab/MisLocus`](https://huggingface.co/datasets/carpenter-shen-lab/MisLocus)
(DOI: [`10.57967/hf/12509`](https://doi.org/10.57967/hf/12509), revision
[pinned in the input manifest](../configs/analysis/inputs.json)).

Published feature matrices under `features/<representation>/<batch>.parquet` are
already cleaned, plate-normalized, and feature-selected as scored in the paper.
**Skip `pipeline/06_preprocess_profiles.py` when using published features: do not
normalize them again.** Single-cell crops (`single_cell_crops/`) and pretrained
SubCell encoder weights are only needed for Level 3 extraction or retraining.

## Downloading

Use `mislocus download` (from [`carpenter-shen-lab/mislocus`](https://github.com/carpenter-shen-lab/mislocus))
for standard benchmark use and Level 1 / Level 2 reproduction, or
`pipeline/00_download_dataset.py` for pipeline-style downloads. Set `HF_SHA` and
`MISLOCUS_DATA` as in the [setup](../README.md#setup).

| Command / Script | Source | When you need it |
|---|---|---|
| `pixi run --locked mislocus download --revision "$HF_SHA"` | HF dataset `carpenter-shen-lab/MisLocus` | Core bundle (~860 MB): manifests, labels, HPA table, intensity baselines, released scores, and `paper_results.parquet`. |
| `pixi run --locked mislocus download --revision "$HF_SHA" --features <setting>` | HF dataset `carpenter-shen-lab/MisLocus` | Level 2 rescoring from precomputed per-cell features (`--all-features` for all 42 settings). |
| `pixi run --locked mislocus download --revision "$HF_SHA" --crops <batch>` | HF dataset `carpenter-shen-lab/MisLocus` | Level 3 training or feature extraction from `128x128` 4-channel single-cell crops (`--all-crops` for all 6 batches). |
| `pixi run python pipeline/00b_download_subcell_weights.py` | CZI public S3 (`czi-subcell-public.s3.amazonaws.com/models/`) | Level 3 SubCell extraction (`08a`) or fine-tuning (`08c`). |
| `$MISLOCUS_DATA/labels/expert/derive_expert_labels.py` | Lacoste et al. (2024) Table S1 | Local derivation of copyrighted expert labels (`L0_author`, SHA-256 verified). |

### Pointing `mislocus-paper` at the dataset

```bash
export MISLOCUS_DATA=/path/to/mislocus-data
export MISLOCUS_EXPERT_LABELS=/path/to/localization_labels.csv
export MISLOCUS_PAPER=/path/to/MisLocus-preprint

# Level 1: rebuild and verify all 28 paper assets and quoted numbers
make numbers

# Rescore one setting using CUDA for XGBoost
pixi run --locked mislocus download --revision "$HF_SHA" --features sc-ft-vit
pixi run -e gpu score --setting sc-ft-vit --task xgb --backend gpu --compare
pixi run score --setting sc-ft-vit --task pa --compare
```

### Batch identifiers

| Batch | ID | Biological replicate pair |
|---|---|---|
| 7 | `2024_01_23_Batch_7` | B7 / B8 |
| 8 | `2024_02_06_Batch_8` | B7 / B8 |
| 13 | `2025_01_27_Batch_13` | B13 / B14 |
| 14 | `2025_01_28_Batch_14` | B13 / B14 |
| 15 | `2025_03_17_Batch_15` | B15 / B16 |
| 16 | `2025_03_17_Batch_16` | B15 / B16 |

## Unified layout

```
mislocus-data/
├── single_cell_crops/<batch>/shard-NN.tar.gz   # raw 128x128 uint16 4ch crops
├── sample/                                     # ~1.2 GB inspection subset
├── manifest/                                   # alleles, wells, cohorts, heldout_genes, manifest_Batch_*.parquet
├── features/                                   # 42 settings' per-batch parquets, settings.yaml, columns.json
├── intensity/                                  # per-cell intensities & confound matching configs
├── labels/                                     # blinded_majority.csv, expert derive script, annotations
├── hpa/                                        # hpa_gene_localization.parquet
├── models/<setting>/                           # split/run metadata JSONs only (no .ckpt/.pt weights)
├── results/                                    # scores, scores-confound, reports, analyses, paper_results.parquet
├── scripts/make_crops.py                       # verified crop extractor
├── PROVENANCE.tsv                              # per-file SHA-256 provenance manifest
├── LICENSE                                     # original and third-party terms
└── README.md
```

Fine-tuned model checkpoints are excluded. The release includes extracted features.
See the [training instructions](../README.md#setup) for the required external weights.

## External annotations

The [code license](../LICENSE) covers code. MisLocus contributors license their original
data under CC BY 4.0. External resources retain their terms. The Human Protein Atlas
[license and citation guidance](https://www.proteinatlas.org/about/licence) applies to
the curated HPA table. The following two inputs include clinical and predictor data.

- `manifest/alleles.parquet` is the benchmark inventory. The T4 launcher validates its digest.
- `labels/variant_annotations.parquet` is the larger annotation collection. The legacy ClinVar
  and predictor loaders read this file from `MISLOCUS_DATA`. Without that variable they check
  `data/` and then `~/.cache/mislocus/data/`. Set `MISLOCUS_VARIANT_ANNOTATIONS` to a separately
  authorized local copy to override this lookup. Keep that copy outside the code repository.

The tables incorporate [dbNSFP v5.0a](https://dist.genos.us/release/dbNSFP5.0a.readme.txt),
including MutPred v1.2 (`MutPred_score`). The [academic license](https://www.dbnsfp.org/license/)
is CC BY-NC-ND 4.0. Individual components may have separate terms. Check the conditions for
your use before sharing tables or per-allele predictor labels.
