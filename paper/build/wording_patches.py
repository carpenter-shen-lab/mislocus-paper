"""Paper wording edits that the walk-through session made by hand to generated tables (2026-11-15/16), codified.

Applied last, after the generators and the numeric post-build patches. Each edit names its files and must match
at least once, so a regenerated table that no longer needs an edit fails loudly instead of drifting silently.

  1. Baseline rename: the context-stain (DNA, AGP, Mito) intensity baseline "Morphology-only" is "Intensity context"
     (row label at the start of a table row).
  2. Intensity GFP is a single feature, so cosine retrieval (PA) of 1-D profiles is not meaningful: its PA cells
     read "n/m" instead of "--" (supp-strict.tex: 8 PA cells, table1b.tex: 4 PA cells).
  3. (retired) supp-track3.tex header "XGB (v2)" -> "XGB": the generator now writes "XGBoost".

Usage: python wording_patches.py <figures/rebuttal_v2 dir>
"""
import re
import sys
from pathlib import Path

D = Path(sys.argv[1])
RENAME = ['supp-strict.tex', 'supp-predictors-strict-xgb.tex', 'supp-predictors-strict-pa.tex', 'supp-hpa.tex',
          'table1a.tex', 'table1b.tex', 'supp-lacoste.tex', 'supp-gene-balanced.tex', 'supp-lacoste-all.tex']
NM = {'supp-strict.tex': 8, 'table1b.tex': 4}


def edit(name, fn):
    p = D / name
    old = p.read_text()
    new, n = fn(old)
    if n == 0:
        raise SystemExit(f'wording patch did not apply: {name}')
    p.write_text(new)
    print(f'{name}: {n} edit(s)')


for name in RENAME:
    edit(name, lambda t: re.subn(r'^Morphology-only & ', 'Intensity context & ', t, flags=re.M))
for name, k in NM.items():
    pat = re.compile(r'^(Intensity GFP(?: & [^&]+?)+?)((?: & --){%d}) \\\\$' % k, re.M)
    edit(name, lambda t, k=k: pat.subn(lambda m: m.group(1) + ' & n/m' * k + ' \\\\', t))
# (3. The supp-track3.tex header is now emitted as "XGBoost" by build_paper_items.py itself, 2026-11-16.)
