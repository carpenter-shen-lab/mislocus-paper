# Provenance

This repository is a cleaned copy of branch `rebuttal/unified` of `the analysis repository` at the annotated tag
`submitted-nov-18` (commit `ddf68d4dab6970c4463cd23aa66e0a495b4edfac`), the code that produced the results of the submitted paper
(`the paper repository` tag `submitted-nov-18`, commit `67dfecc697ad0169fd8c72a505676187f6078c76`). It starts a fresh
history: the original history, the issue trail and the run records (`evidence/`) stay in the original repository.

Changes from the original tree:
- removed: `evidence/` (run records, blinded-rater answers and keys), the archive builder, the submitted-protocol (v1)
  classification entry points (`09_*`, `10_*`, `11_*`, `23_*`-`25_*`, `28_*`), pilots and gates, the DINOv3 ViT-B and well-level
  cell-count scoring paths (both left out of the paper), the mirror-tree rebuild, duplicate vendored SubCell copies (now one copy);
- moved: `scripts/` into `pipeline/`, `analyses/<section>/`, `paper/` and `tools/` (map in `LEGACY_NAMES.md`);
- paths: data are read from `$MISLOCUS_DATA`; the builders' original host paths resolve through `paper/paths.py`; configs use
  environment variables;
- level 1 reads the majority-of-three blinded labels instead of the individual answers (same labels, checked), and the example
  figure whose builder needs individual answers is a static asset;
- scoring for level 2 calls the `mislocus` package, whose code reproduces the paper's scores exactly.

Validation of this repository against the paper (37/37 assets, the paper's quoted numbers, rescoring from features) is recorded
with the release build (`release/VALIDATION.md`).
