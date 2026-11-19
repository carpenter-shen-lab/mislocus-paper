# SubCell allele-v2 release code (rebuttal #3 copy)

This directory is the exact code that trained and exported the released fine-tuned SubCell
models, plus a small, tested patch for the held-out-gene experiment of issue #3.

## Where it comes from
- Copied file by file from the export job's clean checkout:
  `/analysis/training/subcell-training/cf70fbaedf64874907730f8b8db3a62d79149164/jobs/extraction-s42-all-20260923-v1/source`
  (commit `e3060373`, `run-spec.json` `code_sha256` `891e0a44…`). Before patching, the copied
  files reproduce `code_sha256 = 891e0a4429f3ae818a69517ce3e080fb787e174df8afc69b0f4cad1a91a5f382`.
- The training loop is the same as the campaign snapshot that trained the released models
  (`production-20260923-v2/source.tar.gz`, commit `03b19615`, `code_sha256 1d7ca821…`).
  The only differences are non-scientific: a guard against resuming finished runs
  (`require_resumable`), extra determinism fields in `runtime_info`, a resolved output path
  and the stricter selection-score check in `verify_selection`. Model, data, loss, optimizer,
  schedule, augmentation and selection are identical (`subcell_protocol.py`,
  `subcell_finetune.py` unchanged).
- `pixi.lock` is the release lock (`e543d837…`); the matching locked environment is
  the export job's `.pixi/envs/subcell` (torch 2.4.1, lightning 2.6.1).

## Rebuttal patch (issue #3)
- `subcell_manifest.py`
  - `drop_holdout_genes`: removes every cell (reference and variants, all splits) of the
    held-out genes, rebuilds the sorted class vocabulary and re-applies the release checks
    (evaluation alleles must be training classes; at least 8 training cells per class).
  - `derive_holdout_preflight` (CLI `scripts/08f_derive_holdout_preflight.py`): new v2
    preflight = verified parent preflight minus the held-out genes. Crops, release and the
    extraction receipt are the parent's. The fixed T3 validation list is the parent's list
    restricted to retained alleles (same cells). `preflight.json` gains a `holdout` block
    binding the parent preflight hash and the split config hash.
  - `release_tables(..., holdout_genes=None)`: optional switch; the default keeps the
    global "Evaluation alleles absent from training" check unchanged.
- `subcell_extract.py`: `--training-preflight` (fine-tuned mode only). The checkpoint may
  be bound to a held-out training preflight while `--preflight` stays the full cell index
  that is embedded. The training preflight must load, declare this exact parent preflight,
  share its release/crops/extraction receipt, and its manifest must equal the parent minus
  the declared genes. The binding is recorded in `extraction.json` (`training_preflight`).
  Without the flag, behaviour is unchanged.
- Tests: `tests/test_subcell_holdout.py` (run with the other 26 release tests).

Run tests with `PYTHONPATH=src:vendor/subcell_embed CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests`
from this directory, using the locked subcell environment.

## Optional 2-channel (bg) fine-tuning (issue #3, 2026-11-12)
- `subcell_protocol.py`: `CHANNEL_SETS` (`rybg` default, `bg` = DNA, GFP), `channel_files()`,
  `model_config(family, num_channels=4)`, `resolved_protocol(family, channel_set='rybg')`. The default
  resolved identity equals the one recorded in the released `run.json` files (tested).
  `validate_config` accepts an optional `channels: bg`.
- `MisLocusSubCellDataset(..., channel_files=None)` and `AlleleDataModule(..., channel_files=None)`:
  `None` reads the released four channels.
- `08c_train_subcell_finetune.py` and `subcell_extract.py` take the channel set from the config / the
  checkpoint identity (default rybg).
- Recipe difference to report: `RemoveChannel` only acts on >2 channels, so it is inactive for bg
  (with 4 channels it blanks one of the three context channels with p=0.25).
- Tests: `tests/test_subcell_channels.py`.

## Optional 3-channel (rbg) fine-tuning (issue #33, 2026-11-15)
- `CHANNEL_SETS['rbg'] = ['agp', 'dna', 'gfp']` (AGP->red, DNA->blue, GFP->green; the channel order of the
  HPA-pretrained `rbg/vit_supcon_model`, i.e. the frozen 3ch `subcell_portable_rbg_vit` setting);
  `model_config(family, num_channels)` accepts 2, 3 or 4. `validate_config` accepts `channels: rbg`.
- The resolved identity records `remove_channel_active = (channels > 2)`: unchanged for bg (False; equal to the
  recorded #3 bg run identity, tested) and for rybg (no extra keys; equal to the released run.json, tested), True for rbg.
- Recipe difference to report: `RemoveChannel` never blanks the last (GFP) channel, so with rbg it blanks one of
  the two context channels (AGP, DNA) with p=0.25; with rybg one of three (AGP, Mito, DNA); with bg it is inactive.
- Tests (`tests/test_subcell_channels.py`): rbg changes only the channel list and the patch embedding; the
  HPA-pretrained rbg ViT loads strictly into the 3-channel model; RemoveChannel blanks AGP or DNA, never GFP;
  the dataset reads AGP, DNA, GFP in that order.
