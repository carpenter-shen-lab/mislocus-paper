"""Check the typed ClinVar cells of tab:val_ft_channel_grid and tab:val_channel_ablation against clinical_inline_cells.py output.
Table 2 convention (clinical-align): p and p2 are two-sided within-gene permutation BH q. Every cell is the AUROC with
$^{*}$ where q < 0.05 (both tables, user decision 2026-11-17); the cell text must equal the 'cell' column exactly.
Usage: python check_inline_clinical.py 6-5_validation_robustness.tex inline-cells.csv
"""
import csv, re, sys
tex = open(sys.argv[1]).read()
cells = [r for r in csv.DictReader(open(sys.argv[2])) if r['cohort'] == 'any_available']
val = {(r['table'], r['row'], r['task']): r for r in cells}
bad = 0


def blk(label):
    i = tex.index('\\label{' + label + '}')
    return tex[i:tex.index('\\end{tabular}', i)]


def pfmt(p):
    p = float(p)
    return '$<$0.001' if p < 0.001 else f'{p:.3f}' if p < 0.01 else f'{p:.2f}'


# channel grid
cur = None
for line in blk('tab:val_ft_channel_grid').split('\n'):
    m = re.search(r'textit\{SubCell (ViT|MAE)\}', line)
    if m:
        cur = 'SubCell ' + m.group(1); continue
    c = [x.strip() for x in line.rstrip().rstrip('\\').split(' & ')]
    if len(c) == 8 and c[0] in ('Fine-tuned', 'Frozen'):
        r = val[('tab:rebuttal_channel_grid', f'{cur} {c[0]} {c[1]}', 'xgb')]
        exp = r['cell']
        ok = c[4] == exp
        bad += not ok
        print(('ok  ' if ok else 'BAD ') + f'channel grid {cur} {c[0]} {c[1]}: paper {c[4]} | source {exp} (q {float(r["p"]):.4f}, {float(r["p2"]):.4f})')
# context-only
FEAT = {'GFP': 'GFP', 'ALL': 'ALL', 'Context only': 'Context only'}
cur = None
for line in blk('tab:val_channel_ablation').split('\n'):
    c = [x.strip() for x in line.rstrip().rstrip('\\').split(' & ')]
    if len(c) != 7 or c[1] not in FEAT:
        continue
    cur = c[0] or cur
    parts = [x.strip() for x in c[4].split(' / ')]
    for task, txt in zip(('xgb', 'pa'), parts):
        r = val[('tab:rebuttal_nogfp', f'{cur} {c[1]}', task)]
        exp = r['cell'].split(' / ')[0] if '/' in r['cell'] else r['cell']
        ok = txt == exp
        bad += not ok
        print(('ok  ' if ok else 'BAD ') + f'context-only {cur} {c[1]} {task}: paper {txt} | source {exp} (q {float(r["p"]):.4f})')
print('BAD cells:', bad)
sys.exit(1 if bad else 0)
