"""Supplementary figure (issue #39): examples from the blinded visual scoring, held-out three-rater set only.

Extends runs/issue-34-manual/make_supp_figure.py (same layout, size and style): it takes the exact page images
shown to all three raters (runs/issue-34-manual/colleague/page/img, 174 items: 162 held-out-gene variants and
12 reference-vs-reference control pairs), uses the bottom row (normalized per cell), and orders the sides so the
reference is on the left. Each title gives the majority-of-three label and the votes (raters calling a clear
relocalization / raters with a definite answer; 'different in brightness only' counts as same, 'unsure' is ignored).
Selection: the four expert-called mislocalizations of the previous figure (identical images, all held-out items)
and the control pair that all three raters rated the same. The script asserts that every selected item is in the
three-rater set and that its majority label matches the intended one.
Usage: python make_supp_figure_heldout.py <out_prefix>
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import csv
import sys

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

B = WORK + 'runs/issue-34-manual/colleague'
out = sys.argv[1]
key = {r['item']: r for r in csv.DictReader(open(f'{B}/key.csv'))}
ans = {r['item']: r for r in csv.DictReader(open(f'{B}/results-3raters/three-rater-answers.csv'))}
# (item, display name, expert change, intended majority label)
ITEMS = [('c165', 'PMP22 C109R', 'plasma membrane → ER', 1), ('c106', 'PMP22 L80P', 'plasma membrane → ER', 1),
         ('c104', 'RP2 C86Y', 'plasma membrane → Golgi', 1), ('c146', 'NR0B1 N440I', 'cytoplasm + nucleus → cytoplasm', 1),
         ('c124', 'TPM1 (control: two reference wells)', 'no change expected', 0)]


def votes(item):
    y = [int(ans[item][k]) for k in ('y1', 'y2', 'y3') if ans[item][k] != '']
    s = sum(y)
    m = 1 if s >= 2 else (0 if len(y) - s >= 2 else None)
    return m, s, len(y)


rows = []
fig, axes = plt.subplots(len(ITEMS), 1, figsize=(10, 1.55 * len(ITEMS)))
for ax, (item, name, change, want) in zip(axes, ITEMS):
    m, s, n = votes(item)
    assert m == want, (item, m, want)
    k = key[item]
    assert (k['stratum'] == 'negctrl') == (want == 0)
    im = np.asarray(Image.open(f'{B}/page/img/{item}-gfp.webp').convert('L'))
    h, w = im.shape
    norm = im[h // 2:, :]  # bottom row: normalized per cell
    a, b = norm[:, : w // 2], norm[:, w // 2:]
    if k.get('variant_side') == 'A':  # put the reference on the left
        a, b = b, a
    gap = np.zeros((norm.shape[0], 24), dtype=norm.dtype)
    ax.imshow(np.hstack([a, gap, b]), cmap='gray', vmin=0, vmax=255)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    lab = 'different' if m else 'same'
    left = 'reference well 1' if k['stratum'] == 'negctrl' else 'reference'
    right = 'reference well 2' if k['stratum'] == 'negctrl' else 'variant'
    head = f'expert: {change}' if want else change
    ax.set_title(f'{name}  ·  {head}  ·  majority of three raters: {lab} ({s if m else n - s}/{n})', fontsize=8, loc='left')
    ax.text(0.25, -0.08, left, transform=ax.transAxes, ha='center', va='top', fontsize=7)
    ax.text(0.75, -0.08, right, transform=ax.transAxes, ha='center', va='top', fontsize=7)
    rows.append(dict(item=item, display=name, stratum=k['stratum'], answers='/'.join(ans[item][c] for c in ('a1', 'a2', 'a3')),
                     majority=lab, votes_for_majority=f'{s if m else n - s}/{n}'))
fig.tight_layout(h_pad=1.2)
for ext in ['pdf', 'png']:
    fig.savefig(f'{out}.{ext}', dpi=200, bbox_inches='tight')
with open(f'{out}-items.csv', 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader(); wr.writerows(rows)
print('saved', out)
for r in rows:
    print(r)
