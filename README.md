# mislocus-paper

[**Paper (arXiv:2612.29218)**](https://arxiv.org/abs/2612.29218) · [PDF (v1)](https://arxiv.org/pdf/2612.29218v1) · [DOI](https://doi.org/10.48550/arXiv.2612.29218)

Code behind every table, figure, and number of the MisLocus paper. It reproduces the paper at three levels, from the released results down to the single-cell images. The standalone benchmark package for scoring your own representation lives at [`carpenter-shen-lab/mislocus`](https://github.com/carpenter-shen-lab/mislocus), and this repository uses it for every shared evaluation axis. The unified dataset (features, single-cell crops, manifests, results, labels, HPA table, and intensity baselines) is hosted on Hugging Face at [`carpenter-shen-lab/MisLocus`](https://huggingface.co/datasets/carpenter-shen-lab/MisLocus) (DOI: [`10.57967/hf/12509`](https://doi.org/10.57967/hf/12509), revision `4fc15bcdfb77e47f8a037b0deb3ca3413ab0e481`).

## Setup

Requires `pixi >= 0.68` (tested on `0.68.1`; the repository uses `pixi.lock` format version 7). Install the locked Pixi environments and download the dataset with `mislocus download` (provided by [`carpenter-shen-lab/mislocus`](https://github.com/carpenter-shen-lab/mislocus)):

```bash
pixi install --locked
# Also run pixi install --locked -e gpu on a CUDA host for exact XGBoost rescoring.
export HF_SHA=$(pixi run --locked python -c 'import json; print(json.load(open("configs/analysis/inputs.json"))["revision"])')
export MISLOCUS_DATA="$HOME/.cache/mislocus/$HF_SHA"
pixi run --locked mislocus download --revision "$HF_SHA" --dest "$MISLOCUS_DATA"

# Run once. Keep the copyrighted sources and derived labels outside the repository.
pixi run --locked python "$MISLOCUS_DATA/labels/expert/derive_expert_labels.py" \
  --source-dir "$HOME/.cache/mislocus/lacoste" --output "$HOME/.cache/mislocus/expert-$HF_SHA"
export MISLOCUS_EXPERT_LABELS="$HOME/.cache/mislocus/expert-$HF_SHA/localization_labels.csv"
export MISLOCUS_PAPER=/path/to/MisLocus-preprint
make numbers  # builds and verifies the paper before checking its claims
```

The core download (about 860 MB) supports Level 1. For Level 2, follow the
[feature download and T4 v2 guide](docs/reproduce.md). The full launcher evaluates nine settings.
The [configuration index](configs/README.md) distinguishes supported inputs from historical experiments.

For Level 3 (training or extracting features from single-cell crops), you can also download single-cell crop shards with `mislocus download` or `pixi run python pipeline/00_download_dataset.py`. Note that the released Hugging Face manifest and `single_cell_crops` already ship pre-filtered after A.1 site- and cell-level QC; if starting from raw Cell Painting Gallery TIFFs and SQLite tables, the upstream A.1 steps are `analyses/channel_ablations/generate_cp_profiles_sqlite.py` (SQLite-to-profiles merge), `pipeline/03_site_image_qc.py`, `pipeline/04_select_cells.py`, and `pipeline/05_extract_crops.py`.

Level 3 SubCell extraction and fine-tuning require the HPA-pretrained SubCell encoders published by the CZI SubCell authors. Run `pixi run python pipeline/00b_download_subcell_weights.py` to download them from CZI's public S3 bucket and verify each file against the SHA-256 of the weights used in the paper. Canonical allele-v2 SubCell fine-tuning uses `pipeline/08a_prepare_subcell.py` followed by `pipeline/08c_train_subcell_allele_v2.py` (`configs/subcell_allele_v2/`) and `pipeline/08d_extract_subcell_allele_v2.py` (legacy `08c_train_subcell_finetune.py`, `08d_extract_subcell_finetune_embeddings.py`, and `configs/subcell_finetune_*.yaml` are deprecated and retained only for historical compatibility). Fine-tuned SubCell and Cytoself model checkpoints are not redistributed, and can be reproduced from the single-cell crops using the Level 3 training scripts together with the public CZI SubCell pretrained weights.

The expert labels are derived from Lacoste et al. (2024) Table S1, which is copyrighted. Running `$MISLOCUS_DATA/labels/expert/derive_expert_labels.py` downloads Table S1, verifies its SHA-256, and generates `localization_labels.csv` locally. The label paths and hashes in `configs/analysis/settings-v2.json` and `any_rule_fixes.json` document the original run. For reproduction, use `MISLOCUS_EXPERT_LABELS` as shown above.

## Three reproduction levels

| Level | From | Command | Time | Checked against |
|---|---|---|---|---|
| 1 | released scores and reports (`$MISLOCUS_DATA/results`) | `make paper` (`pixi run paper`) | ~15 min, CPU | `paper/MANIFEST.json`: all 28 manifest entries (25 manuscript assets + 3 verification intermediates) byte-for-byte (`build/verification.md`), and inline manuscript table checks. Then `make numbers` checks every number quoted in the paper (`build/KEY_NUMBERS.md`). |
| 2 | released features (`$MISLOCUS_DATA/features`) | `pixi run -e gpu score --setting <setting> --task xgb --backend gpu --compare` and `--task pa` (`pipeline/score.py`, via `mislocus`). Reports: `pipeline/reports/` | minutes per setting and batch (XGBoost on GPU) | the released scores: same classifiers, AUROCs, and hit calls, exact with the pinned versions |
| 3 | single-cell crops (`$MISLOCUS_DATA/single_cell_crops`) | `analyses/channel_ablations/generate_cp_profiles_sqlite.py`, `pipeline/03_site_image_qc.py`, `pipeline/04_select_cells.py`, `pipeline/05_extract_crops.py` (raw TIFFs/SQLite only; HF manifest ships pre-filtered), `pipeline/01_prepare_cell_crops.py`, `pipeline/06_preprocess_profiles.py`, training and extraction `pipeline/07*`, `pipeline/08a_prepare_subcell.py` + `pipeline/08c_train_subcell_allele_v2.py` (`configs/subcell_allele_v2/`) + `pipeline/08d_extract_subcell_allele_v2.py` | days, GPU | the released features (`$MISLOCUS_DATA/features`) and public CZI SubCell pretrained weights |

Level 1 uses the core dataset, the locally derived labels and the manuscript checkout. Settings are named as in the paper (`configs/settings.yaml`, 42 settings). See `LEGACY_NAMES.md` for the mapping between paper names, dataset setting IDs, and moved script paths, and `docs/reproduce.md` for T4 v2 and the legacy v1 sensitivity analysis.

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

Individual blinded-rater answers and answer keys are not released (only the majority-of-three consensus labels are published in the dataset). Response letters, internal run records, fine-tuned model checkpoints, and analysis host paths are also omitted. The number checker flags 14 entries as `PRIVATE INPUT`, including vote counts in Table 9 and Figure 10. You can recompute majority-versus-expert agreement from the released consensus and locally derived expert labels.

## Tests

Run `pixi run --locked test` for the default suite. To cover the separate SubCell tests
on a host with the SubCell environment, use the vendored model modules and the same pytest tools.

```bash
pixi install --locked -e pytest
pixi install --locked -e subcell
PYTHONPATH="$PWD/src:$PWD/vendor/subcell_embed:$PWD/.pixi/envs/pytest/lib/python3.12/site-packages" \
  CUDA_VISIBLE_DEVICES="" pixi run --locked -e subcell python -m pytest -q -p no:cacheprovider \
  tests/test_subcell*.py tests/test_fixed_scale.py tests/test_frozen_channel_grid.py
```

## Licenses

- Code in this repository is licensed under the **BSD-3-Clause** license (see [`LICENSE`](LICENSE)).
- The [dataset notices](https://huggingface.co/datasets/carpenter-shen-lab/MisLocus/blob/main/LICENSE) distinguish original MisLocus data (CC BY 4.0) from third-party content. [dbNSFP v5.0a](https://dist.genos.us/release/dbNSFP5.0a.readme.txt) is the academic branch ([CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)). See [upstream terms](https://www.dbnsfp.org/license/) and [annotation sources](docs/dataset_bundle.md#external-annotations) before reuse or redistribution.
- Third-party vendored code in `vendor/` and external pretrained weights (CZI SubCell, DINOv3) remain subject to their respective upstream licenses.
