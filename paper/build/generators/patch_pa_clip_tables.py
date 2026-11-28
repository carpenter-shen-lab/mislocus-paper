"""Patch the PA mAP columns of supp-gene-balanced.tex from the clipped CSV, and mark 1-D intensity PA as not meaningful (n/m)."""
import csv, os, re
import sys as _sys, pathlib as _pl  # paper/paths.py: legacy roots and the build folder
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK as _WORK, FIG as _FIG  # noqa: E402
D = str(_FIG)
g = {r['setting']: r for r in csv.DictReader(open(os.path.join(D, 'supp-gene-balanced.csv')))}
p = os.path.join(D, 'supp-gene-balanced.tex')
out = []
for line in open(p).read().split('\n'):
    name = line.split(' & ')[0] if ' & ' in line else None
    key = name.replace('\\&', '&') if name else None
    if key in g and line.rstrip().endswith('\\\\'):
        cells = line.rstrip()[:-2].rstrip().split(' & ')
        r = g[key]
        if key == 'Intensity GFP':
            cells[-5:] = ['n/m'] * 5
        elif r['pa_score_pooled'] not in ('', 'nan'):
            cells[-2] = f"{float(r['pa_score_pooled']):.3f}"
            cells[-1] = f"{float(r['pa_score_gene_macro']):.3f}"
        line = ' & '.join(cells) + ' \\\\'
    out.append(line)
open(p, 'w').write('\n'.join(out))
# supp-lacoste: Intensity GFP PA columns
p = os.path.join(D, 'supp-lacoste.tex')
t = open(p).read()
t = re.sub(r'^(Intensity GFP( & [^&\\]+){5}) & -- & -- & -- & -- & -- \\\\', lambda m: m.group(1) + ' & n/m & n/m & n/m & n/m & n/m \\\\', t, flags=re.M)
open(p, 'w').write(t)
print('patched')
