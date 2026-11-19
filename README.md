# mislocus-paper

The code behind every table, figure and number of the MisLocus paper (submitted revision, ICLR 2027), cleaned for readers and
reviewers. It reproduces the paper at three levels, from the released results down to the images. The benchmark itself, for
scoring your own representation, is the separate package [`mislocus`](../mislocus); this repository uses it for every shared axis.

Status: local build, not released. Licences are still to be decided.

## Setup

```bash
pixi install                      # CPU (levels 1 and 2 for retrieval)
pixi install -e gpu               # XGBoost on CUDA (level 2 exactness; the paper fitted classifiers on GPU)
export MISLOCUS_DATA=/path/to/mislocus-data                # the dataset folder (features, scores, reports, labels)
export MISLOCUS_EXPERT_LABELS=/path/to/localization_labels.csv   # derive once: $MISLOCUS_DATA/labels/expert/derive_expert_labels.py
export MISLOCUS_PAPER=/path/to/paper-source                # the paper's LaTeX source (only for the number check and one held-out table)
```

Level 3 also needs the HPA-pretrained SubCell encoders, published by the SubCell authors: `python pipeline/00b_download_subcell_weights.py`
downloads them from their public bucket and checks each file against the sha256 of the weights the paper used.

The expert labels are derived from Lacoste et al. (2024) Table S1, which is copyrighted: the script downloads it and checks its
sha256, so the labels are made on your machine.

## Three reproduction levels

| Level | From | Command | Time | Checked against |
|---|---|---|---|---|
| 1 | released scores and reports (`$MISLOCUS_DATA/results`) | `make paper` (`pixi run paper`) | ~25 min, CPU | `paper/MANIFEST.json`: all 37 assets byte for byte (`build/verification.md`); then `make numbers`: every number the paper quotes (`build/KEY_NUMBERS.md`) |
| 2 | released features (`$MISLOCUS_DATA/features`) | `pixi run -e gpu score --setting <setting> --task xgb --backend gpu --compare` and `--task pa` (`pipeline/score.py`, via `mislocus`); reports: `pipeline/reports/` | minutes per setting and batch (XGBoost on GPU) | the released scores: same classifiers, AUROCs and hit calls, exact with the pinned versions |
| 3 | images (the public crop release) | `pipeline/01_prepare_cell_crops.py` (or `$MISLOCUS_DATA/scripts/make_crops.py`), `pipeline/06_preprocess_profiles.py`, training and extraction `pipeline/07*`, `pipeline/08*` with `configs/` | days, GPU | the released features and checkpoints (`$MISLOCUS_DATA/models`) |

Level 1 runs only on what `$MISLOCUS_DATA` holds; it was verified in a sandbox where nothing else was readable. Settings are named
as in the paper (`configs/settings.yaml`, 42 settings); `LEGACY_NAMES.md` maps every name and moved file to the original analysis
repository (`rebuttal/unified`, tag `submitted-nov-18`).

## Layout

| Folder | Content |
|---|---|
| `paper/` | `make_paper.py` (level 1), the table and figure builders (`build/`, `items/`), `paths.py` (where builders read: the dataset and the build folder), `static/` (12 assets not built here), `MANIFEST.json`, `ASSETS.md` (every asset and its builder), `reference/` (earlier computed tables the number check reads) |
| `pipeline/` | download, crops, preprocessing, Cytoself and SubCell training and extraction, scoring (`score.py`, `21_evaluate_features.py`), reports (`reports/`: hit-rate, clinical, gene-balanced and label-metric tables) |
| `analyses/` | one folder per paper section: `heldout_genes`, `channel_grid`, `channel_ablations`, `intensity_matching`, `context_only`, `fixed_scale`, `baselines`, `hit_rule`, `topk`, `hpa`, `channel_attribution`, `paired_cells`, `ranking` |
| `configs/` | `settings.yaml` (the settings registry), analysis protocol, training and extraction configs (paths as `${MISLOCUS_DATA}`, `${MISLOCUS_WORK}`, `${MISLOCUS_CROPS}`, `${SUBCELL_WEIGHTS}`) |
| `src/prot_loc_benchmark/` | the shared library of the pipeline and analyses |
| `vendor/` | SubCell (embedding, portable inference, the release training code `subcell_v2_release`) and Cytoself |
| `tests/` | unit tests (`make test`) |

## What is not here

Individual blinded-rater answers and answer keys (only the majority-of-three labels are released, in the dataset), the response
letters, the issue-by-issue run records and the analysis host's paths. Fourteen of the paper's quoted numbers (Table 8 vote counts,
the example figure's vote counts, the majority-versus-expert agreement) need individual answers; the number check lists them as
`PRIVATE INPUT`. They were checked on the full record before release.
