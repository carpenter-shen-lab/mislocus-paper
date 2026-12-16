# Reproduce the declared feature analysis

The supported route is: pinned downloaded inputs → explicit scoring → saved
score reports → tables and figures. Numerical functions live in `src/`;
the scripts are entrypoints. The launcher only calls them sequentially.

## Inputs and environment

Requires `pixi >= 0.68` (tested on `0.68.1`; the repository uses `pixi.lock` format version 7).
Install the locked package/environment with `pixi install --locked -e default`
(and `pixi install --locked -e gpu` for CUDA XGBoost).

Download the released dataset (`$MISLOCUS_DATA`) from Hugging Face
([`carpenter-shen-lab/MisLocus`](https://huggingface.co/datasets/carpenter-shen-lab/MisLocus),
DOI [`10.57967/hf/12495`](https://doi.org/10.57967/hf/12495), revision
`885881188b449f5b71aeda8ea22a9163b40c91a2`) with
`pixi run mislocus download --dest /path/to/mislocus-data`, or pin the payloads listed in
`configs/analysis/inputs.json` at its immutable dataset revision. Keep their
relative dataset paths below a chosen data root; older downloader remapping into
`data/interim` uses different paths. Inputs total about 101.5 GB. Released
cleaned features must not be normalized again. The launcher requires the files
locally and performs no automatic downloads. Admission checks payload/specification
hashes and separately checks the bundled curated HPA annotation; it does not
label existing files fresh downloads.

## Paper protocol: T4 v2

The paper's evaluation protocol is **T4 v2**, declared in
`configs/analysis/settings-v2.json` and specified in `docs/protocol_v2.md`. It
uses `at_least_two_of_three` training plates (T1–T3), a `<= 5.0` training class
imbalance cap for both variants and NC/PC controls (`same_as_variants`), Šidák
per-batch percentile `0.95^(1/k)` at hit calling (`--any-rule sidak`), and
gene-balanced reporting.

### Option A: Per-setting rescoring via `mislocus` (Level 2)

For setting-by-setting reproduction from `$MISLOCUS_DATA/features`, download the
setting's feature files with `mislocus download --features <setting>` and run
`pipeline/score.py` (backed by the `mislocus` package, implementing T4 v2). For
GPU XGBoost, pin one allocated GPU via `CUDA_VISIBLE_DEVICES` (or pass
`--gpu-uuid <FULL_GPU_UUID>` when using `pipeline/21_evaluate_features.py` or
`pipeline/23_run_analysis.py`):

```bash
pixi run mislocus download --dest /path/to/mislocus-data --features cellprofiler-gfp
CUDA_VISIBLE_DEVICES=<FULL_GPU_UUID> pixi run -e gpu score --setting cellprofiler-gfp --task xgb --backend gpu --compare
pixi run score --setting cellprofiler-gfp --task pa --compare
```

### Option B: Full launcher run (T4 v2)

Pass `--settings configs/analysis/settings-v2.json` to `pipeline/23_run_analysis.py`
(see `docs/protocol_v2.md` for full T4 v2 launcher details):

```bash
pixi run -e default python pipeline/23_run_analysis.py plan \
  --settings configs/analysis/settings-v2.json \
  --data-root data/public-features --output results/reproduction-v2

pixi run -e default python pipeline/23_run_analysis.py run \
  --settings configs/analysis/settings-v2.json \
  --data-root data/public-features --output results/reproduction-v2 \
  --executor-config /path/to/executor.json \
  --cpus 8 --workers 2 --memory-gib 64 --seconds 1800
```

### Option C: Direct `pipeline/21_evaluate_features.py` & reporting calls (T4 v2)

If calling `pipeline/21_evaluate_features.py` directly rather than via
`pipeline/score.py` or `settings-v2.json`, you **must** pass the T4 v2 flags
explicitly (since CLI defaults remain at legacy T4 v1 for regression parity):

```bash
pixi run -e gpu python pipeline/21_evaluate_features.py xgb \
  --features /path/to/features.parquet \
  --spec /path/to/spec.json \
  --batch 2025_01_27_Batch_13 \
  --backend gpu --gpu-uuid FULL_UUID \
  --train-plate-rule at_least_two_of_three \
  --max-imbalance 5.0 \
  --control-eligibility same_as_variants \
  --output results/reproduction-v2/scores/xgb/<setting>/2025_01_27_Batch_13
```

When aggregating completed evaluator directories with
`pipeline/reports/22_report_clinical.py`, pass `--any-rule sidak` (and
`--all-rule all_retained_batches` for the T4 v2 strict rule), then compute
gene-balanced tables with `pipeline/reports/27_gene_balanced_tables.py`:

```bash
pixi run -e default python pipeline/reports/22_report_clinical.py \
  --task xgb \
  --completed-input <model> <batch> <completed_eval_dir> \
  --setting <model> <channel> \
  --annotations /path/to/alleles.parquet \
  --any-rule sidak --all-rule all_retained_batches \
  --output results/reproduction-v2/reports/xgb

pixi run -e default python pipeline/reports/27_gene_balanced_tables.py \
  --report xgb results/reproduction-v2/reports/xgb \
  --report pa results/reproduction-v2/reports/pa \
  --output results/reproduction-v2/reports/gene-balanced
```

## Legacy T4 v1 sensitivity protocol

`configs/analysis/settings.json` and the CLI defaults of
`pipeline/21_evaluate_features.py` (`--train-plate-rule all_three`,
`--max-imbalance 3.0`, `--control-eligibility native`, and
`22_report_clinical.py --any-rule lenient`) implement the **legacy T4 v1
sensitivity protocol** (`mislocus-baseline-2026-11-11-v1`, nine settings, six
batches, five available-control exceptions). Those defaults are intentionally
retained unchanged so v1 regression tests remain green.

## Launcher, executor, and runtime notes

Planning creates no outputs and runs no numerical work. `pipeline/24_pool_hpa.py`
first selects T4 WT cells from every declared batch and the sorted common
channel features; the evaluator then calculates direct per-gene medians.

The executor configuration contains structured command prefixes, as shown in
`configs/analysis/executor.example.json`; replace the placeholder paths with
your existing job supervisor. Each prefix receives a unique `{job}` plus
`{cpus}`, `{memory_gib}`, `{seconds}` and `{gpu_uuid}` placeholders. Commands
are passed as argument lists, never shell text. The CPU example matches this
project's existing bounded supervisor, which acquires both shared allocation
locks. Do not wrap the whole launcher in another process holding the same locks.

The executor must enforce the allocation: at most 8 CPUs, 64 GiB actual RAM,
512 tasks and 1800 seconds per job. Internal third-party pools can reserve
substantial virtual memory even for small inputs; the 8-GiB address cap was
insufficient for unmodified DuckDB in validation. Configure an appropriate
existing allocation; do not change the numerical method to fit a smaller cap.

The default CPU analysis is not a bit-exact CUDA reproduction. GPU execution
requires `--backend gpu --gpu-uuid FULL_UUID`, the compatible GPU environment,
and a `gpu` executor prefix enforcing one allocated GPU, 8192 MiB GPU memory,
the CPU/RAM/task/time ceilings, and physical-RSS monitoring without the CUDA-
breaking address cap. The example deliberately does not invent a GPU supervisor.
The caller must supply the existing qualified executor. Runtime/build/hardware
conditions remain part of any exact historical reproduction claim.

## Outputs and failure behavior

Use a fresh output directory. There is no resume engine or cross-run
calibration reuse. Scores and controls are computed together. The launcher
stops on the first failed command and preserves its log and partial outputs.
`steps.jsonl` records commands and exit status; `completion.json` is written
only after all requested commands succeed. Supervisors retain resource receipts.

Reports consume only completed evaluator directories, verify saved scores,
controls and output hashes, and retain cohort denominators and annotation
exclusions. `pipeline/reports/22_report_clinical.py` can also consume explicitly
declared raw score tables, for which producer calibration remains the caller's
responsibility. Coarse and strict label eligibility are independent. Missing
hypothesis tests keep adjusted p-values unavailable.

`analyses/hit_rule/26_calibrate_hit_rules.py` reads the same completed
evaluator directories for one task and reports the NC/PC control hit rate of
each aggregated replicate rule. Control units are well-vs-well null comparisons
repeated on corresponding platemaps of both batches of a pair. The script also
searches the per-batch percentile that brings each rule's pooled control rate
to 5%, and checks it against the independence value and leave-one-control-gene-out.
It then recomputes variant cohorts with `hit_cohorts`, reports gene-bootstrap
CIs and ranking stability, and saves per-allele calls for every condition.
`pipeline/reports/25_export_tables.py --calibration-report` exports its tables.
`--reference-report` is optional and requires a native per-batch p95 report
(not a Šidák report, per `26_calibrate_hit_rules.py`). Example:

```bash
pixi run -e default python analyses/hit_rule/26_calibrate_hit_rules.py --task xgb \
  --scores-root results/reproduction-v2/scores/xgb \
  --max-imbalance-sensitivity 5 --output results/calibration/xgb
```

`analyses/hit_rule/27_any_rule_fixes.py` applies the two fixes of the either-batch
rule that are pre-declared in `configs/analysis/any_rule_fixes.json`:
- a Šidák per-batch percentile `0.95^(1/k)`;
- a Fisher or Stouffer combination of empirical control p-values.

It reports both next to the original, strict and matched-5% rules, with control
validation and author-positive agreement.

`pipeline/reports/25_export_tables.py` preserves full-precision CSVs and produces
generic LaTeX tables. `pipeline/reports/28_plot_results.py` saves the exact
plotted data for distributions, hit rates, F1 and HPA retrieval. These are not
manuscript-specific violin assets.

`pipeline/reports/27_gene_balanced_tables.py --report xgb <reports/xgb> --report pa <reports/pa> --output <dir>`
re-weights completed reports by reference protein (gene) without changing any
score or call: pooled, gene macro-average and variant-balanced draws (at most k
alleles per gene, k = 1, 3, 5, 1000 draws) of the mean XGB AUROC, PA normalized
mAP and hit rates (ANY and both ALL rules), gene-weighted and within-gene
(label permutation within gene) clinical/predictor agreement, gene-bootstrap
intervals, and Kendall tau / top-k ranking stability. It re-derives the hit
cohorts from the bound score files and refuses to write if its pooled weighting
does not reproduce the report. Functions live in
`prot_loc_benchmark.benchmark.gene_balanced`. Optional `--extra-hits TASK FILE`
re-weights alternative per-allele hit calls (for example recalibrated hit rules)
the same way. Gene-balanced main tables come from
`pipeline/reports/25_export_tables.py --gene-balanced <27 output> --output <dir>`
(gene macro-average with gene-bootstrap CI first, pooled beside it; within-gene
clinical statistics first), and figures from
`pipeline/reports/28_plot_results.py --gene-balanced-tables <dir>/<task> --output <figdir>`,
which uses the same bar panels as the pooled figures plus CI whiskers and hollow
pooled markers. The pooled defaults of both scripts are unchanged.
