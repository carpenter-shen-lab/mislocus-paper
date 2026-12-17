# Running the paper protocol

Use [inputs.json](analysis/inputs.json) and [settings-v2.json](analysis/settings-v2.json) together.
These are the defaults for `pipeline/23_run_analysis.py`. The [reproduction guide](../docs/reproduce.md)
covers the nine-setting launcher and the separate per-setting route. Select [settings.json](analysis/settings.json)
explicitly for the T4 v1 sensitivity analysis.

## Historical experiment configurations

The original input paths under `representations/` refer to the analysis workspace.
The revision fields in these files do not establish that those paths are present on Hugging Face.
We keep the files in place because scripts and regression tests use the original split,
feature specifications and matching rules. Use the released scores to rebuild the paper.

| Directory | Historical input manifests | References | Same digest at a different path | No matching digest |
|---|---:|---:|---:|---:|
| [rebuttal_a](rebuttal_a/) | 9 | 54 | 36 | 18 |
| [rebuttal_b](rebuttal_b/) | 4 | 48 | 48 | 0 |
| [rebuttal_g](rebuttal_g/) | 2 | 18 | 18 | 0 |
| [rebuttal_m](rebuttal_m/) | 1 | 24 | 18 | 6 |
| Total | 16 | 144 | 120 | 24 |

The unmatched references comprise 18 Cytoself matrices and 6 DINO ViT-B matrices.
The latter also lack local specification files. The counts describe references, so repeated files
can contribute more than once. Do not substitute similar model or seed names when hashes differ.
The two [matched v2 settings](rebuttal_p/) depend on additional local matching inputs.
These settings are separate from the 16 historical input manifests above.
