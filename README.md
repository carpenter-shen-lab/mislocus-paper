# mislocus-paper

Code behind every table, figure, and number of the MisLocus paper. It reproduces the paper at three levels, from the released results down to the single-cell images. The standalone benchmark package for scoring your own representation lives at [`carpenter-shen-lab/mislocus`](https://github.com/carpenter-shen-lab/mislocus), and this repository uses it for every shared evaluation axis. The unified dataset (features, single-cell crops, manifests, results, labels, HPA table, and intensity baselines) is hosted on Hugging Face at [`carpenter-shen-lab/MisLocus`](https://huggingface.co/datasets/carpenter-shen-lab/MisLocus) (DOI: [`10.57967/hf/12495`](https://doi.org/10.57967/hf/12495), revision `885881188b449f5b71aeda8ea22a9163b40c91a2`).

## Setup

Requires `pixi >= 0.68` (tested on `0.68.1`; the repository uses `pixi.lock` format version 7). Install the locked Pixi environments and download the dataset with `mislocus download` (provided by [`carpenter-shen-lab/mislocus`](https://github.com/carpenter-shen-lab/mislocus)):

```bash
pixi install                      # CPU (levels 1 and 2 for retrieval)
pixi install -e gpu               # XGBoost on CUDA (level 2 exactness, since the paper fitted classifiers on GPU)

# Download the released dataset (results, features, manifests, labels) from Hugging Face
pixi run mislocus download --dest /path/to/mislocus-data

export MISLOCUS_DATA=/path/to/mislocus-data                # dataset folder (features, results, manifests, labels)
export MISLOCUS_EXPERT_LABELS=/path/to/localization_labels.csv   # derive once via $MISLOCUS_DATA/labels/expert/derive_expert_labels.py
export MISLOCUS_PAPER=/path/to/paper-source                # paper LaTeX source (only for make numbers and one held-out table)
```

For Level 3 (training or extracting features from single-cell crops), you can also download single-cell crop shards with `mislocus download` or `pixi run python pipeline/00_download_dataset.py`. Note that the released Hugging Face manifest and `single_cell_crops` already ship pre-filtered after A.1 site- and cell-level QC; if starting from raw Cell Painting Gallery TIFFs and SQLite tables, the upstream A.1 steps are `analyses/channel_ablations/generate_cp_profiles_sqlite.py` (SQLite-to-profiles merge), `pipeline/03_site_image_qc.py`, `pipeline/04_select_cells.py`, and `pipeline/05_extract_crops.py`.

Level 3 SubCell extraction and fine-tuning require the HPA-pretrained SubCell encoders published by the CZI SubCell authors. Run `pixi run python pipeline/00b_download_subcell_weights.py` to download them from CZI's public S3 bucket and verify each file against the SHA-256 of the weights used in the paper. Canonical allele-v2 SubCell fine-tuning uses `pipeline/08a_prepare_subcell.py` followed by `pipeline/08c_train_subcell_allele_v2.py` (`configs/subcell_allele_v2/`) and `pipeline/08d_extract_subcell_allele_v2.py` (legacy `08c_train_subcell_finetune.py`, `08d_extract_subcell_finetune_embeddings.py`, and `configs/subcell_finetune_*.yaml` are deprecated and retained only for historical compatibility). Fine-tuned SubCell and Cytoself model checkpoints are not redistributed, and can be reproduced from the single-cell crops using the Level 3 training scripts together with the public CZI SubCell pretrained weights.

The expert labels are derived from Lacoste et al. (2024) Table S1, which is copyrighted. Running `$MISLOCUS_DATA/labels/expert/derive_expert_labels.py` downloads Table S1, verifies its SHA-256, and generates `localization_labels.csv` locally on your machine.

## Three reproduction levels

| Level | From | Command | Time | Checked against |
|---|---|---|---|---|
| 1 | released scores and reports (`$MISLOCUS_DATA/results`) | `make paper` (`pixi run paper`) | ~15 min, CPU | `paper/MANIFEST.json`: all 28 manifest entries (25 manuscript assets + 3 verification intermediates) byte-for-byte (`build/verification.md`), and inline manuscript table checks. Then `make numbers` checks every number quoted in the paper (`build/KEY_NUMBERS.md`). |
| 2 | released features (`$MISLOCUS_DATA/features`) | `pixi run -e gpu score --setting <setting> --task xgb --backend gpu --compare` and `--task pa` (`pipeline/score.py`, via `mislocus`). Reports: `pipeline/reports/` | minutes per setting and batch (XGBoost on GPU) | the released scores: same classifiers, AUROCs, and hit calls, exact with the pinned versions |
| 3 | single-cell crops (`$MISLOCUS_DATA/single_cell_crops`) | `analyses/channel_ablations/generate_cp_profiles_sqlite.py`, `pipeline/03_site_image_qc.py`, `pipeline/04_select_cells.py`, `pipeline/05_extract_crops.py` (raw TIFFs/SQLite only; HF manifest ships pre-filtered), `pipeline/01_prepare_cell_crops.py`, `pipeline/06_preprocess_profiles.py`, training and extraction `pipeline/07*`, `pipeline/08a_prepare_subcell.py` + `pipeline/08c_train_subcell_allele_v2.py` (`configs/subcell_allele_v2/`) + `pipeline/08d_extract_subcell_allele_v2.py` | days, GPU | the released features (`$MISLOCUS_DATA/features`) and public CZI SubCell pretrained weights |

Level 1 runs only on what `$MISLOCUS_DATA` holds. It was verified in a sandbox where nothing else was readable. Settings are named as in the paper (`configs/settings.yaml`, 42 settings). See `LEGACY_NAMES.md` for the mapping between paper names, dataset setting IDs, and moved script paths, and `docs/reproduce.md` for the paper's T4 v2 protocol vs. legacy T4 v1 defaults.

## Layout

| Folder | Content |
|---|---|
| `paper/` | `make_paper.py` (level 1), the table and figure builders (`build/`, `items/`), `paths.py` (resolves legacy paths onto `$MISLOCUS_DATA` and `$MISLOCUS_BUILD`), `static/` (3 static assets), `MANIFEST.json`, `ASSETS.md` (every asset and its builder), `reference/` (reference tables read by the number check) |
| `pipeline/` | download, A.1 QC & crops (`03*`–`05*`, `01*`), preprocessing, Cytoself and SubCell training (`08a_prepare_subcell.py`, `08c_train_subcell_allele_v2.py`) and extraction (`08d_extract_subcell_allele_v2.py`), scoring (`score.py`, `21_evaluate_features.py`), reports (`reports/`: hit-rate, clinical, gene-balanced, and label-metric tables) |
| `analyses/` | one folder per paper section: `heldout_genes`, `channel_grid`, `channel_ablations`, `intensity_matching`, `context_only`, `fixed_scale`, `baselines`, `hit_rule`, `topk`, `hpa`, `channel_attribution`, `paired_cells`, `ranking` |
| `configs/` | `settings.yaml` (the settings registry), analysis protocol, training and extraction configs (paths parameterized with `${MISLOCUS_DATA}`, `${MISLOCUS_WORK}`, `${MISLOCUS_CROPS}`, `${SUBCELL_WEIGHTS}`) |
| `src/prot_loc_benchmark/` | shared library for the pipeline and analyses |
| `vendor/` | SubCell (embedding, portable inference, and `subcell_v2_release` training code) and Cytoself |
| `tests/` | unit tests (`make test`) |

## What is not here

Individual blinded-rater answers and answer keys are not released (only the majority-of-three consensus labels are published in the dataset). Response letters, internal run records, fine-tuned model checkpoints, and analysis host paths are also omitted. Fourteen of the paper's quoted numbers (Table 8 vote counts, the example figure's vote counts, and majority-versus-expert agreement) require individual rater answers. The number check lists them as `PRIVATE INPUT`, and they were verified on the full record before release.

## Licenses

- Code in this repository is licensed under the **BSD-3-Clause** license (see [`LICENSE`](LICENSE)).
- The MisLocus dataset at [`carpenter-shen-lab/MisLocus`](https://huggingface.co/datasets/carpenter-shen-lab/MisLocus) (DOI: [`10.57967/hf/12495`](https://doi.org/10.57967/hf/12495), revision `885881188b449f5b71aeda8ea22a9163b40c91a2`) is licensed under **CC-BY-4.0**.
- Third-party vendored code in `vendor/` and external pretrained weights (CZI SubCell, DINOv3) remain subject to their respective upstream licenses.
