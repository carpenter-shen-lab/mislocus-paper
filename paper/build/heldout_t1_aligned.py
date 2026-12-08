"""Held-out-gene table (tab:rebuttal_heldout_t1) with one shared gene-bootstrap draw for every model (issue #39).

The published blocks came from three runs of two scripts (#3 harmonized heldout_table1_standard.py, #33/#37
channel_grid_tables.py), each advancing its random stream setting by setting, so the same model got different CIs in
different blocks. Here every block uses the same draws: per gene subset (all, held-out, seen genes) 2,000 resamples of
the sorted gene list from default_rng(0), applied to every model (paired differences use the same resamples), and for
"held-out minus seen" independent held-out and seen resamples from default_rng(2). Point estimates do not depend on the
draw: the script asserts they equal the published ones (and the #37 MAE rows) to the printed precision.
PA (held-out genes, per-variant values floored at 0) and Expert cells are point values and are kept from the paper.
Layout (2026-11-18): blocks SubCell ViT, SubCell MAE and Cytoself, each retrained model with its references and the
retrained-minus-reference rows; no seed runs, no duplicated rows (LAYOUT). PA and Expert point values are read from the
paper table in either the earlier or the restructured layout.
Usage: heldout_t1_aligned.py PAPER_6-5.tex MAE_BLOCK.tex OUT_DIR  (writes heldout-t1-aligned.tex, heldout-t1-aligned.csv)
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC, FIG  # noqa: E402,F401
import csv
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl

RUNS = (WORK + 'runs')
V3 = RUNS / 'issue-3'
SRC = {   # model key -> (comparison dir with xgb-any_available-wide.parquet, column)
    'vit_ho4': (V3 / 'comparison-v2-final', 'holdout'), 'vit_s42': (V3 / 'comparison-v2-final', 's42'),
    'vit_fz4': (V3 / 'comparison-v2-final', 'frozen4ch'), 'vit_fz3': (V3 / 'comparison-v2-final', 'frozen3ch'),
    'mae_ho4': (V3 / 'comparison-v2-mae', 'holdout'), 'mae_s42': (V3 / 'comparison-v2-mae', 's42'),
    'mae_fz4': (V3 / 'comparison-v2-mae', 'frozen4ch'), 'mae_fz3': (V3 / 'comparison-v2-mae', 'frozen3ch'),
    'cyto_ho': (V3 / 'comparison-v2-cyto', 'holdout'), 'cyto_s42': (V3 / 'comparison-v2-cyto', 's42'),
    'cyto_rel': (V3 / 'comparison-v2-cyto-s43', 'released'),
    # seed-43 Cytoself retrained without the held-out genes (holdout_v1_s43_r2), against the released Cytoself (seed 43)
    'cyto_ho43': (V3 / 'comparison-v2-cyto-s43', 'holdout'),
    'vit_ho2': (RUNS / 'issue-33/comparison/heldout', 'ho2ch'), 'vit_fz2': (RUNS / 'issue-33/comparison/heldout', 'fz2ch'),
    'vit_ho3': (RUNS / 'issue-33/comparison/heldout', 'ho3ch'),
    'mae_ho2': (RUNS / 'issue-37/comparison-mae/heldout', 'ho2ch'), 'mae_fz2': (RUNS / 'issue-37/comparison-mae/heldout', 'fz2ch'),
    'mae_ho3': (RUNS / 'issue-37/comparison-mae/heldout', 'ho3ch'),
}
SAME = [('vit_fz3', RUNS / 'issue-33/comparison/heldout', 'fz3ch'), ('mae_fz3', RUNS / 'issue-37/comparison-mae/heldout', 'fz3ch'),
        ('vit_ho4', RUNS / 'issue-33/comparison/heldout', 'ho4ch'), ('vit_fz4', RUNS / 'issue-33/comparison/heldout', 'fz4ch'),
        ('mae_ho4', RUNS / 'issue-37/comparison-mae/heldout', 'ho4ch'), ('mae_fz4', RUNS / 'issue-37/comparison-mae/heldout', 'fz4ch'),
        ('cyto_rel', V3 / 'comparison-v2-cyto', 'released')]   # released Cytoself: same scores in the seed-42 and seed-43 comparisons
# table layout: (block title, [(row label, model)], [(difference label, a, b)])
BLOCKS = [
    (r'SubCell ViT, fine-tuned', [('Retrained without held-out genes', 'vit_ho4'), ('Released (seed 42)', 'vit_s42'),
                                  ('Frozen, four channels', 'vit_fz4'), ('Frozen, three channels', 'vit_fz3')],
     [('Difference vs released (seed 42)', 'vit_ho4', 'vit_s42')]),
    (r'SubCell MAE, fine-tuned', [('Retrained without held-out genes', 'mae_ho4'), ('Released (seed 42)', 'mae_s42'),
                                  ('Frozen, four channels', 'mae_fz4'), ('Frozen, three channels', 'mae_fz3')],
     [('Difference vs released (seed 42)', 'mae_ho4', 'mae_s42')]),
    (r'Cytoself (trained from scratch)', [('Retrained without held-out genes', 'cyto_ho'), ('Trained on all genes (seed 42)', 'cyto_s42'),
                                          ('Released (seed 43)', 'cyto_rel')],
     [('Difference vs trained on all genes (seed 42)', 'cyto_ho', 'cyto_s42')]),
    (r'SubCell ViT, fine-tuned on two (DNA, GFP) or three channels (AGP, DNA, GFP)',
     [('Two channels, without held-out genes', 'vit_ho2'), ('Four channels, without held-out genes', 'vit_ho4'), ('Frozen, two channels', 'vit_fz2')],
     [('Difference vs frozen, two channels', 'vit_ho2', 'vit_fz2')],
     [('Three channels, without held-out genes', 'vit_ho3'), ('Frozen, three channels', 'vit_fz3')],
     [('Difference vs frozen, three channels', 'vit_ho3', 'vit_fz3')]),
    (r'SubCell MAE, fine-tuned on two (DNA, GFP) or three channels (AGP, DNA, GFP)',
     [('Two channels, without held-out genes', 'mae_ho2'), ('Frozen, two channels', 'mae_fz2')],
     [('Difference vs frozen, two channels', 'mae_ho2', 'mae_fz2')],
     [('Three channels, without held-out genes', 'mae_ho3'), ('Frozen, three channels', 'mae_fz3')],
     [('Difference vs frozen, three channels', 'mae_ho3', 'mae_fz3')]),
]
B = 2000


def load(d, col):
    w = pl.read_parquet(d / 'xgb-any_available-wide.parquet')
    return w.select('allele', 'gene', 'held_out', pl.col('score_' + col).alias('s')).drop_nulls('s')


# per-allele identity of the models that appear in two sources (same frozen/retrained model across blocks)
for key, d, col in SAME:
    a, b = load(*SRC[key]), load(d, col)
    j = a.join(b, on='allele', how='full', coalesce=True)
    assert j['s'].is_not_null().all() and j['s_right'].is_not_null().all(), key
    assert (j['s'] - j['s_right']).abs().max() < 1e-12, (key, d)

data = {k: load(*v) for k, v in SRC.items()}
genes = {}
for k, f in data.items():
    for sub, g in (('all', f), ('held_out', f.filter(pl.col('held_out'))), ('seen', f.filter(~pl.col('held_out')))):
        gs = sorted(g['gene'].unique().to_list())
        assert genes.setdefault(sub, gs) == gs, (k, sub)
rng = np.random.default_rng(0)
IDX = {sub: np.stack([rng.integers(0, len(genes[sub]), len(genes[sub])) for _ in range(B)]) for sub in ('all', 'held_out', 'seen')}
rng2 = np.random.default_rng(2)
DID = {sub: np.stack([rng2.integers(0, len(genes[sub]), len(genes[sub])) for _ in range(B)]) for sub in ('held_out', 'seen')}
# all-genes column (2026-11-18, user decision via e2): the Table 1 resamples, gene_balanced.gene_bootstrap_counts(n_genes, 2000,
# default_rng(0)) over the sorted gene list, as gene_balanced.balanced_means draws them for the gene-macro score of Table 1; shared
# by every row, so each all-genes CI equals the Table 1 cell of the same released model (asserted below). The held-out and seen
# columns and every difference row keep their own draws above (IDX['held_out'], IDX['seen'], DID), which are unchanged.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from prot_loc_benchmark.benchmark import gene_balanced as _gb  # noqa: E402
T1BOOT = _gb.gene_bootstrap_counts(len(genes['all']), B, np.random.default_rng(0))


def gm(k, sub):
    f = data[k]
    f = f if sub == 'all' else f.filter(pl.col('held_out') == (sub == 'held_out'))
    t = pl.DataFrame({'gene': genes[sub]}).join(f.group_by('gene').agg(pl.col('s').mean()), on='gene', how='left')
    v = t['s'].to_numpy()
    assert not np.isnan(v).any()
    return v


def est(v, idx):
    d = v[idx].mean(1)
    return float(v.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def est_all(v):
    """All-genes gene-macro mean and CI on the Table 1 resamples (multiplicities, as balanced_means)."""
    d = (T1BOOT @ v) / len(v)
    return float(v.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def ci(m, lo, hi):
    return f'{m:.3f} [{lo:.3f}, {hi:.3f}]'


def sg(v):   # text mode, as the paper (4e8a88f): \textminus for negatives (also -0.000), + for the rest
    s = f'{v:+.3f}'
    return s.replace('-', '\\textminus', 1) if s.startswith('-') else s


def dci(m, lo, hi):
    return f'{sg(m)} [{sg(lo)}, {sg(hi)}]'


paper, mae_block, out = Path(sys.argv[1]).read_text(), Path(sys.argv[2]).read_text(), Path(sys.argv[3])
tab = paper[paper.index(r'\label{tab:val_heldout_retraining}'):]
tab = tab[:tab.index(r'\bottomrule')]
# The paper's blocks are matched by position (block order and row order as in BLOCKS); the paper may relabel rows and
# block titles (def47d9: "SC ft/ViT", "SC frozen 3ch/ViT", ...), and its labels are kept in the output.


def parse(text):
    blocks = []
    for line in text.split('\n'):
        m = re.match(r'\\multicolumn\{6\}\{l\}\{\\textbf\{(.*)\}\} \\\\', line)
        if m:
            blocks.append((m.group(1), []))
        elif line.rstrip().endswith('\\\\') and ' & ' in line and blocks:
            blocks[-1][1].append([x.strip() for x in re.split(r'(?<!\\)&', line.rstrip()[:-2])])
    return blocks


# Point values of the PA and Expert columns per model, read from the paper table in either layout: the layout of BLOCKS above (by
# position, before 2026-11-18) or the restructured LAYOUT below (by row label).
LABEL = {'vit_ho4': 'SC ft/ViT, retrained', 'vit_s42': 'SC ft/ViT', 'vit_fz4': 'SC frozen 4ch/ViT',
         'vit_ho3': 'SC ft 3ch/ViT, retrained', 'vit_fz3': 'SC frozen 3ch/ViT', 'vit_ho2': 'SC ft 2ch/ViT, retrained', 'vit_fz2': 'SC frozen 2ch/ViT',
         'mae_ho4': 'SC ft/MAE, retrained', 'mae_s42': 'SC ft/MAE', 'mae_fz4': 'SC frozen 4ch/MAE',
         'mae_ho3': 'SC ft 3ch/MAE, retrained', 'mae_fz3': 'SC frozen 3ch/MAE', 'mae_ho2': 'SC ft 2ch/MAE, retrained', 'mae_fz2': 'SC frozen 2ch/MAE',
}
# Cytoself (2026-11-18, seed 43 throughout): the released model and its retraining without the held-out genes
# (runs/issue-3/cytoself/models/holdout_v1_s43_r2, comparison runs/issue-3/comparison-v2-cyto-s43). The seed-42 rows
# ('cyto_ho', 'cyto_s42', comparison-v2-cyto) are no longer in the table.
LABEL.update({'cyto_ho43': 'Cytoself, retrained', 'cyto_rel': 'Cytoself'})
# restructured table (2026-11-18): every row a different model, no seed runs as rows, setting names as in the other tables;
# groups of (rows, [(subject, reference)]) per block; each difference row is subject minus reference on the same bootstrap draws
LAYOUT = [
    ('SubCell ViT', [(['vit_ho4', 'vit_s42', 'vit_fz4'], [('vit_ho4', 'vit_s42'), ('vit_ho4', 'vit_fz4')]),
                     (['vit_ho3', 'vit_fz3'], [('vit_ho3', 'vit_fz3')]),
                     (['vit_ho2', 'vit_fz2'], [('vit_ho2', 'vit_fz2')])]),
    ('SubCell MAE', [(['mae_ho4', 'mae_s42', 'mae_fz4'], [('mae_ho4', 'mae_s42'), ('mae_ho4', 'mae_fz4')]),
                     (['mae_ho3', 'mae_fz3'], [('mae_ho3', 'mae_fz3')]),
                     (['mae_ho2', 'mae_fz2'], [('mae_ho2', 'mae_fz2')])]),
    ('Cytoself', [(['cyto_ho43', 'cyto_rel'], [('cyto_ho43', 'cyto_rel')])]),
]
REF_NAME = {'vit_s42': 'SC ft/ViT', 'mae_s42': 'SC ft/MAE'}
# PA and Expert point values of models that are not (yet) in the paper table, computed as for the other rows: PA = gene-balanced
# mean of the per-variant mAP_norm floored at 0 over the held-out genes (pa-any_available-wide.parquet), Expert = XGBoost AUROC
# against the L0_author (Lacoste) labels on the held-out genes, any_available cohort, and positives called (TP / n_pos).
# compute_point() reproduces the paper's seed-42 Cytoself cells (0.304 / 0.86 (9/9), 0.309 / 0.83 (9/9)) and the released
# Cytoself cells of the earlier layout (0.204 / 0.87 (9/9)).
COMPUTED = ['cyto_ho43', 'cyto_rel']


def compute_point(d, col):
    w = pl.read_parquet(d / 'pa-any_available-wide.parquet').filter(pl.col('held_out'))
    f = w.select('gene', pl.col('score_' + col).clip(lower_bound=0).alias('s')).drop_nulls('s')
    assert f.height == 162, (d, col, f.height)
    pa = f.group_by('gene').agg(pl.col('s').mean())['s'].mean()
    m = pl.read_csv(d / 'xgb-label-metrics-heldout.csv').filter(
        (pl.col('representation') == col) & (pl.col('cohort') == 'any_available') & (pl.col('tier') == 'L0_author')).unique()
    assert m.height == 1, (d, col, m.height)
    r = m.row(0, named=True)
    assert (r['n_pos'], r['n_neg']) == (9, 11), r
    return f'{pa:.3f}', f"{r['AUROC']:.2f} ({r['TP']}/{r['n_pos']})"


for k, want in (('cyto_ho', ('0.304', '0.86 (9/9)')), ('cyto_s42', ('0.309', '0.83 (9/9)')), ('cyto_rel', ('0.204', '0.87 (9/9)'))):
    assert compute_point(*SRC[k]) == want, (k, compute_point(*SRC[k]))

old = parse(tab)
point, cells_now = {}, {}   # model -> (PA, Expert); model -> current all/held-out/seen cells (for the cell check)
if [len(r) for _, r in old][:3] == [6, 6, 5]:   # layout of BLOCKS (paper before 2026-11-18)
    if len(old) == len(BLOCKS) - 1:   # paper without the #37 block yet: take its PA/Expert cells from the row file
        old += parse(mae_block)
    assert len(old) == len(BLOCKS), [t for t, _ in old]
    for (title, prows), blk in zip(old, BLOCKS):
        prows = list(prows)
        groups = blk[1:]
        for gi in range(0, len(groups), 2):
            for lab, k in groups[gi]:
                r = prows.pop(0)
                point.setdefault(k, (r[4], r[5]))
                cells_now.setdefault(k, r[1:4])
            for _ in groups[gi + 1]:
                prows.pop(0); prows.pop(0)
else:   # restructured layout: rows identified by their label
    key_of = {v: k for k, v in LABEL.items()}
    for _, prows in old:
        for r in prows:
            if r[0] in key_of:
                point[key_of[r[0]]] = (r[4], r[5])
                cells_now[key_of[r[0]]] = r[1:4]
for k in COMPUTED:
    point.setdefault(k, compute_point(*SRC[k]))
missing = [k for k in LABEL if k not in point]
assert not missing, ('models without PA/Expert values in the paper', missing)

lines, rows, changes = [], [], []
# Table 1 (all settings) XGBoost score cells (gene-macro mean [gene-bootstrap CI]) of the paper being read
T1ALL, t1_checked = {}, []
for _l in (FIG / 'table1-profile-all.tex').read_text().split('\n'):
    _c = [x.strip() for x in _l.rstrip().rstrip('\\').rstrip().split(' & ')]
    if len(_c) == 9 and not _l.startswith(('Setting', ' &', '\\')):
        T1ALL[_c[0].replace('\\&', '&')] = _c[3]
pt = lambda s: re.sub(r'\s*\[[^\]]*\]', '', s)   # cell without its CI
for title, groups in LAYOUT:
    lines += ['\\midrule', f'\\multicolumn{{6}}{{l}}{{\\textbf{{{title}}}}} \\\\']
    for models, diffs in groups:
        for k in models:
            e = {'all': est_all(gm(k, 'all')), **{sub: est(gm(k, sub), IDX[sub]) for sub in ('held_out', 'seen')}}
            if LABEL[k] in T1ALL:   # released / frozen model with a Table 1 row: the all-genes cell must equal it
                assert ci(*e['all']) == T1ALL[LABEL[k]], (k, ci(*e['all']), T1ALL[LABEL[k]])
                t1_checked.append(LABEL[k])
            cells = [LABEL[k], ci(*e['all']), ci(*e['held_out']), ci(*e['seen']), *point[k]]
            if k in cells_now:
                for i, col in enumerate(('all', 'held-out', 'seen')):
                    assert pt(cells[i + 1]) == pt(cells_now[k][i]), (k, cells[i + 1], cells_now[k][i])
                    if cells[i + 1] != cells_now[k][i]:
                        changes.append((title, LABEL[k], col, cells_now[k][i], cells[i + 1]))
            lines.append(' & '.join(cells) + ' \\\\')
            rows.append({'block': title, 'row': LABEL[k], 'model': k, **{f'{s}_{q}': v for s in e for q, v in zip(('score', 'lo', 'hi'), e[s])}})
        for a, b in diffs:
            e = {sub: est(gm(a, sub) - gm(b, sub), IDX[sub]) for sub in ('held_out', 'seen')}
            dh, ds = gm(a, 'held_out') - gm(b, 'held_out'), gm(a, 'seen') - gm(b, 'seen')
            draws = dh[DID['held_out']].mean(1) - ds[DID['seen']].mean(1)
            did = (float(dh.mean() - ds.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)))
            lines += [f"\\quad Retrained minus {REF_NAME.get(b, LABEL[b])} & & {dci(*e['held_out'])} & {dci(*e['seen'])} & & \\\\",
                      f'\\quad Held-out minus seen & & {dci(*did)} & & & \\\\']
            rows.append({'block': title, 'row': f'Retrained minus {REF_NAME.get(b, LABEL[b])}', 'model': f'{a}-{b}',
                         **{f'{s}_{q}': v for s in e for q, v in zip(('score', 'lo', 'hi'), e[s])},
                         'did_score': did[0], 'did_lo': did[1], 'did_hi': did[2]})
# differences quoted in the text (in the table since 2026-11-18; same draws), printed for the text check
for a, b in (('vit_ho4', 'vit_fz4'), ('mae_ho4', 'mae_fz4')):
    e = {sub: est(gm(a, sub) - gm(b, sub), IDX[sub]) for sub in ('held_out', 'seen')}
    dh, ds = gm(a, 'held_out') - gm(b, 'held_out'), gm(a, 'seen') - gm(b, 'seen')
    draws = dh[DID['held_out']].mean(1) - ds[DID['seen']].mean(1)
    rows.append({'block': 'text check', 'row': f'{a} minus {b}', 'model': f'{a}-{b}',
                 **{f'{s}_{q}': v for s in e for q, v in zip(('score', 'lo', 'hi'), e[s])},
                 'did_score': float(dh.mean() - ds.mean()), 'did_lo': float(np.percentile(draws, 2.5)), 'did_hi': float(np.percentile(draws, 97.5))})
    print(f'{a} - {b}: held-out {dci(*e["held_out"])}, seen {dci(*e["seen"])}')
out.mkdir(parents=True, exist_ok=True)
(out / 'heldout-t1-aligned.tex').write_text('\n'.join(lines[1:]) + '\n')   # body after \midrule under the header row
with open(out / 'heldout-t1-aligned.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
with open(out / 'heldout-t1-aligned-changes.csv', 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['block', 'row', 'column', 'old', 'new'])
    w.writerows(changes)
print(len(rows), 'rows,', len(changes), 'CI cells changed, point estimates unchanged; all-genes CIs equal Table 1 for', len(t1_checked), 'released/frozen models:', ', '.join(t1_checked))
if changes:
    raise SystemExit(f'{len(changes)} CI cells changed in tab:val_heldout_retraining: {changes}')
