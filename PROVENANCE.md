# Provenance

This repository is a cleaned release snapshot of the internal analysis branch `rebuttal/unified` at tag `submitted-nov-18` (commit `ddf68d4dab6970c4463cd23aa66e0a495b4edfac`), which produced the results for the submitted MisLocus manuscript (tag `submitted-nov-18`, commit `67dfecc697ad0169fd8c72a505676187f6078c76`). It starts a fresh public git history. The original development history, issue trail, and internal run records (`evidence/`) remain internal.

Changes from the internal development tree:
- Removed `evidence/` (run records, blinded-rater answers, and answer keys), the archive builder, the submitted-protocol (v1) classification entry points (`09_*`, `10_*`, `11_*`, `23_*`-`25_*`, `28_*`), pilots and gates, the DINOv3 ViT-B and well-level cell-count scoring paths (both omitted from the paper), the mirror-tree rebuild, and duplicate vendored SubCell copies (consolidated into one copy).
- Moved `scripts/` into `pipeline/`, `analyses/<section>/`, `paper/`, and `tools/` (see `LEGACY_NAMES.md` for the full path map).
- Parameterized paths so data are read from `$MISLOCUS_DATA`, legacy builder paths resolve through `paper/paths.py`, and configs use environment variables.
- Updated Level 1 to read the released majority-of-three blinded labels instead of individual rater answers (producing identical consensus labels), and stored the example figure whose builder requires individual rater answers as a static asset in `paper/static/`.
- Connected Level 2 scoring to the standalone `mislocus` package (`carpenter-shen-lab/mislocus`), which reproduces the paper's scores directly from the released features.

End-to-end validation against the paper (28/28 byte-exact manifest entries and 25/25 synced manuscript assets via `make paper`, quoted numbers via `make numbers`, and Level 2 rescoring from features via `pipeline/score.py --compare`) is reproducible from this repository and the public Hugging Face dataset (`carpenter-shen-lab/MisLocus`).
