# Provenance

This repository is a cleaned release snapshot of the internal analysis branch `rebuttal/unified` at tag `submitted-nov-18` (commit `ddf68d4dab6970c4463cd23aa66e0a495b4edfac`), which produced the results for the submitted MisLocus manuscript (tag `submitted-nov-18`, commit `67dfecc697ad0169fd8c72a505676187f6078c76`). It starts a fresh public git history. The original development history, issue trail, and internal run records (`evidence/`) remain internal.

Changes from the internal development tree:
- Removed `evidence/` (run records, blinded-rater answers, and answer keys), the archive builder, the submitted-protocol (v1) classification entry points (`09_*`, `10_*`, `11_*`, `23_*`-`25_*`, `28_*`), pilots and gates, the DINOv3 ViT-B and well-level cell-count scoring paths (both omitted from the paper), the mirror-tree rebuild, and duplicate vendored SubCell copies (consolidated into one copy).
- Moved `scripts/` into `pipeline/`, `analyses/<section>/`, `paper/`, and `tools/` (see `LEGACY_NAMES.md` for the full path map).
- Parameterized paths so data are read from `$MISLOCUS_DATA`, legacy builder paths resolve through `paper/paths.py`, and configs use environment variables.
- Updated Level 1 to read the released majority-of-three blinded labels instead of individual rater answers (producing identical consensus labels), and stored the example figure whose builder requires individual rater answers as a static asset in `paper/static/`.
- Connected Level 2 scoring to the standalone `mislocus` package (`carpenter-shen-lab/mislocus`), which reproduces the paper's scores directly from the released features.

## Public reproduction scope

The [configuration index](configs/README.md) identifies the supported T4 v2 inputs and the
historical experiment manifests. Paths in older run records describe the original machines.
The public launcher uses the [pinned input manifest](configs/analysis/inputs.json).

The benchmark inventory is `manifest/alleles.parquet`. Legacy predictor loaders use the
[external annotation collection](docs/dataset_bundle.md#external-annotations), previously
duplicated at `annotations/full_allele_collection.parquet`. Both loader paths require exact
agreement per raw field before binning. The dataset and its third-party annotations retain
their source terms.

With the [setup inputs](README.md#setup), `make numbers` builds and checks all 28 manifest
entries (25 manuscript assets and three intermediates) and checks mapped quotes.
The manifest distinguishes generated outputs from static assets. Some claims require
private inputs. See the [reproduction guide](docs/reproduce.md) for feature rescoring
and the CUDA requirement for reproducing GPU-fitted classifiers.
