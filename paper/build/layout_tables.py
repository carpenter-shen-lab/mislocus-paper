"""Main-table layout of 2026-11-17 (issue #39): ClinVar moves from Table 1 to the predictor tables, HPA leaves Table 1. No number changes.

* Table 1 (table1-profile.tex, -all, -main): the HPA column and both within-gene ClinVar columns are removed. The main table is a
  tabular* of \\textwidth with stretched column gaps (no vertical rules), at its own font size. Kept: Setting |
  XGBoost: Expert AUROC, Expert AP, Score, Hits (ctrl) | PA: the same four. Rows, groups and order are unchanged. HPA is in
  supp-hpa (tab:hpa_numbers) and Fig. 2. Main table only (2026-11-18): a "Prec." column after Expert AP in each block, the
  hit-call precision against the expert calls, copied from the "Prec." column of supp-lacoste-all.tex (asserted equal to its cell).
* Table 2 (table2auc-xgb-main) and its appendix version (table2auc-xgb-all, table2auc-pa-all): a "ClinVar" column (within-gene
  ClinVar AUROC of the score and BH-adjusted within-gene permutation p, all available variants) comes first, before AlphaMissense.
  BH family: every scored setting of the task (26 XGBoost, 23 PA settings: the #28 report settings and the fine-tuned channel
  grid, PA without Intensity GFP, which is n/m), the family of the predictor columns (clinical-align 2026-11-17: q from
  runs/issue-39/clinical-align/clinvar-wg.csv, scripts/paper_build/clinvar_wg.py; the PA family had 24 settings with Intensity
  GFP before). The AUROC strings equal the former Table 1 cells and p_BH < 0.05 exactly where Table 1 had its star (both asserted). PA Intensity GFP stays n/m. "Mean" is relabelled
  "Mean" over "(4 predictors)" (two header rows, main table), the appendix Mean [CI] and Difference to best [CI] stay over the four predictors.
* table2auc.csv gets the ClinVar rows (predictor = clinvar). table1.csv is the data source of many generators and keeps its
  columns.
Cell-level check: every remaining Table 1 cell and every predictor, mean and spread cell of the predictor tables is unchanged.
Usage: python layout_tables.py FIG_DIR   (rewrites the six .tex files and table2auc.csv in place; writes layout-check.txt)
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import csv
import math
import re
import sys
from pathlib import Path

FIG = Path(sys.argv[1])
ALLV = (WORK + 'runs/issue-39/clinical-allvariants/within.csv')
ALIGN = (WORK + 'runs/issue-39/clinical-align/clinvar-wg.csv')
STAR = '$^{*}$'
NM_PA = {'Intensity GFP'}
log = []


def fmt_p(p, cap=1e-8):   # as build_main_tables.fmt_p / paper_tables.fmt_p
    if p < cap:
        return f'$<10^{{-{round(-math.log10(cap))}}}$'
    if p < 0.001:
        m, e = f'{p:.1e}'.split('e')
        return f'${m}\\times10^{{-{int(e[1:])}}}$'
    return f'{p:.3f}'


def cells(line):
    return [x.strip() for x in re.split(r'(?<!\\)&', line.rstrip()[:-2])]


def is_row(line):
    return line.rstrip().endswith('\\\\') and ' & ' in line and not line.startswith(('Setting', ' &', '\\', '%'))


# ------------------------------------------------------------------ Table 1
DROP = (1, 4, 9)   # HPA, XGB ClinVar, PA ClinVar
t1clin = {}
# expert-call hit precision (main table): "Prec." cells of supp-lacoste-all (XGB column 3, PA column 8)
lac, lac_by = {}, {}
_lh = cells(next(l for l in (FIG / 'supp-lacoste-all.tex').read_text().split('\n') if l.startswith('Setting & ')))
assert _lh == ['Setting'] + ['+ called', '$-$ called', 'Prec.', 'AUROC [CI]', 'AP'] * 2, _lh
for l in (FIG / 'supp-lacoste-all.tex').read_text().split('\n'):
    if is_row(l):
        c = cells(l)
        assert len(c) == 11, c
        lac[c[0]] = (c[3], c[8])
        # by block and header name (XGBoost = columns 1-5, PA = 6-10), for the header-name check of the main table
        lac_by[c[0]] = {(blk, h): c[1 + 5 * b + i] for b, blk in enumerate(('xgb', 'pa')) for i, h in enumerate(_lh[1:6])}
# positions of the inserted Prec. cells in a main-table row: after Expert AP of each block. Kept row after DROP:
# Setting, xAUROC, xAP, xScore, xHits, pAUROC, pAP, pScore, pHits -> Setting, xAUROC, xAP, xPrec, xScore, xHits, pAUROC, pAP, pPrec,
# pScore, pHits. (Fixed 2026-11-18: the PA Prec. cell was inserted at kept[6], before PA Expert AP, swapping the PA AP and Prec. columns.)
PREC_AT = (3, 8)
MAIN_HEAD = ['Setting'] + ['Expert AUROC', 'Expert AP', 'Prec.', 'Score', 'Hits (ctrl)'] * 2
for name in ('table1-profile.tex', 'table1-profile-all.tex', 'table1-profile-main.tex'):
    path = FIG / name
    MAIN = name == 'table1-profile-main.tex'
    old = path.read_text().split('\n')
    new, n = [], 0
    for l in old:
        if l.startswith('\\begin{tabular}{ll|lllll|lllll}'):
            # main text: full \textwidth at the table's own font size (the paper wraps it in adjustbox max width, which passes it
            # through unscaled); the column gaps stretch, so the vertical rules are dropped (they would sit off-centre in the gaps)
            new.append('\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lllllllllll@{}}' if MAIN else '\\begin{tabular}{l|llll|llll}')
        elif l.startswith('\\end{tabular}') and MAIN:
            new.append('\\end{tabular*}%')
        elif MAIN and l == '\\setlength{\\tabcolsep}{3pt}':
            # 2pt (2026-11-18): with the Prec. columns the 23-row table is 409.4 pt wide at 3pt and 389.4 pt at 2pt (\textwidth
            # 397.5 pt), so it fits at full \tiny size; no end-of-line space, so the box is exactly \textwidth
            new.append('\\setlength{\\tabcolsep}{2pt}%')
        elif MAIN and l == '\\begingroup':
            new.append(l + '%')   # no end-of-line spaces around the tabular*: the box is then exactly \textwidth
        elif l.startswith(' & & \\multicolumn{5}{c|}{Supervised (XGBoost)}'):
            k = 5 if MAIN else 4
            new.append(f' & \\multicolumn{{{k}}}{{c' + ('' if MAIN else '|') + f'}}{{Supervised (XGBoost)}} & \\multicolumn{{{k}}}{{c}}{{Unsupervised retrieval (PA)}} \\\\')
        elif l.startswith('\\cmidrule(lr){3-7}\\cmidrule(lr){8-12}'):
            new.append('\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}' if MAIN else '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}')
        elif l.startswith('Setting & HPA (sig.)'):
            assert cells(l) == ['Setting', 'HPA (sig.)'] + ['Expert AUROC', 'Expert AP', 'ClinVar', 'Score', 'Hits (ctrl)'] * 2, l
            head = ['Expert AUROC', 'Expert AP', 'Prec.', 'Score', 'Hits (ctrl)'] if MAIN else ['Expert AUROC', 'Expert AP', 'Score', 'Hits (ctrl)']
            assert not MAIN or ['Setting'] + head * 2 == MAIN_HEAD
            new.append('Setting & ' + ' & '.join(head * 2) + ' \\\\')
        elif l.startswith('\\multicolumn{12}{l}'):
            new.append(l.replace('\\multicolumn{12}{l}', '\\multicolumn{11}{l}' if MAIN else '\\multicolumn{9}{l}'))
        elif is_row(l):
            c = cells(l)
            assert len(c) == 12, (name, c)
            if name == 'table1-profile-all.tex':
                t1clin[c[0].replace('\\&', '&')] = {'xgb': c[4], 'pa': c[9]}
            kept = [x for i, x in enumerate(c) if i not in DROP]
            if MAIN:
                xp, pp = lac[c[0]]
                kept = kept[:3] + [xp] + kept[3:7] + [pp] + kept[7:]
            new.append(' & '.join(kept) + ' \\\\')
            n += 1
        elif l.startswith('% Revised Table 1'):
            new.append(l + ' Layout of 2026-11-17 (scripts/paper_build/layout_tables.py): HPA and ClinVar columns moved out (supp-hpa, table2auc).')
        else:
            new.append(l)
    # check: the kept cells and all non-row lines other than the header are unchanged
    ro = [cells(l) for l in old if is_row(l)]
    rn = [cells(l) for l in new if is_row(l)]
    assert len(ro) == len(rn) == n
    for a, b in zip(ro, rn):
        if MAIN:
            assert (b[PREC_AT[0]], b[PREC_AT[1]]) == lac[a[0]], (name, a[0])
            # header-name check: every expert cell of both blocks equals the supp-lacoste-all cell of the same name
            hd = {(('xgb', 'pa')[(i - 1) // 5], h): b[i] for i, h in enumerate(MAIN_HEAD) if i > 0}
            ref = lac_by[a[0]]
            assert hd[('xgb', 'Expert AP')] == ref[('xgb', 'AP')] and hd[('pa', 'Expert AP')] == ref[('pa', 'AP')], (name, a[0], 'AP')
            assert hd[('xgb', 'Prec.')] == ref[('xgb', 'Prec.')] and hd[('pa', 'Prec.')] == ref[('pa', 'Prec.')], (name, a[0], 'Prec.')
            assert hd[('xgb', 'Expert AUROC')] == ref[('xgb', 'AUROC [CI]')] and hd[('pa', 'Expert AUROC')] == ref[('pa', 'AUROC [CI]')], (name, a[0], 'AUROC')
            b = [x for i, x in enumerate(b) if i not in PREC_AT]
        assert [x for i, x in enumerate(a) if i not in DROP] == b, (name, a[0])
    path.write_text('\n'.join(new))
    log.append(f'{name}: {n} rows, 3 columns removed, {n * 9} kept cells unchanged' + (f', {2 * n} Prec. cells equal to supp-lacoste-all' if MAIN else ''))

# ------------------------------------------------------------------ ClinVar column (all settings, BH as the Table 1 star)
w = [r for r in csv.DictReader(open(ALLV)) if r['predictor'] == 'clinvar' and r['tier'] == 'coarse']
t2csv = list(csv.DictReader(open(FIG / 'table2auc.csv')))
key = {}   # setting name -> (representation, channel), from table1.csv and the channel-grid names
for r in csv.DictReader(open(FIG / 'table1.csv')):
    key[{'Morphology-only': 'Intensity context'}.get(r['setting'], r['setting'])] = (r['representation'], r['channel'])
key.update({'SC ft 3ch/ViT': ('subcell_finetuned_rbg_vit_s42', 'EMBED'), 'SC ft 2ch/ViT': ('subcell_finetuned_bg_vit_s42', 'EMBED'),
            'SC ft 3ch/MAE': ('subcell_finetuned_rbg_mae_s42', 'EMBED'), 'SC ft 2ch/MAE': ('subcell_finetuned_bg_mae_s42', 'EMBED')})
qa = {(r['task'], r['representation'], r['channel']): r for r in csv.DictReader(open(ALIGN))
      if r['family'] == 'main' and r['predictor'] == 'clinvar' and r['cohort'] == 'any_available'}
wv = {}
for r in w:
    k = (r['task'], r['representation'], r['channel'])
    if k in qa:   # PA Intensity GFP is not in the family (n/m)
        assert abs(float(qa[k]['w']) - float(r['stratified_AUROC'])) < 1e-12 and float(qa[k]['p2_w']) == float(r['stratified_AUROC_perm_p']), k
        wv[k] = (float(r['stratified_AUROC']), float(qa[k]['q_w']))
cv = {}
for s, k in key.items():
    for t in ('xgb', 'pa'):
        if (t, *k) in wv and not (t == 'pa' and s in NM_PA):
            a, q = wv[(t, *k)]
            cv[(s, t)] = (a, q)
            old = t1clin.get(s, {}).get(t)
            if old is not None:   # equal to the former Table 1 cell, and significant exactly where it had its star
                assert old.replace(STAR, '') == f'{a:.2f}', (s, t, old, a)
                assert (STAR in old) == (q < 0.05), (s, t, old, q)
assert all(t1clin[s][t] in ('--', 'n/m') or (s, t) in cv for s in t1clin for t in ('xgb', 'pa')), 'ClinVar cell without a value'
log.append(f'ClinVar column: {len(cv)} task-settings, equal to the former Table 1 cells (2 decimals) and stars (BH q < 0.05 over all scored settings: 26 XGB, 23 PA)')


def add_clinvar(name, task):
    path = FIG / name
    old = path.read_text().split('\n')
    new = []
    for l in old:
        if l.startswith('\\begin{tabular}{l|rr|rr|rr|rr|'):
            new.append(l.replace('{l|rr|', '{l|rr|rr|', 1))
        elif l.startswith(' & \\multicolumn{2}{c|}{AlphaMissense}'):
            if l.rstrip().endswith('& \\\\'):   # main table: "Mean" over "(4 predictors)", so the column is as wide as its values
                l2 = ' & \\multicolumn{2}{c|}{ClinVar} ' + l[1:]
                l2 = l2.rstrip()[:-len('\\\\')].rstrip() + ' Mean \\\\'
            else:   # appendix tables: as published at 79239c0 (no space after the ClinVar header, same rendering)
                l2 = ' & \\multicolumn{2}{c|}{ClinVar}' + l[1:]
            new.append(l2)
        elif l.startswith('\\cmidrule(lr){2-3}'):
            nums = [tuple(map(int, m)) for m in re.findall(r'\\cmidrule\(lr\)\{(\d+)-(\d+)\}', l)]
            new.append(' '.join(f'\\cmidrule(lr){{{a}-{b}}}' for a, b in [(2, 3)] + [(a + 2, b + 2) for a, b in nums]))
        elif l.startswith('Setting & AUROC'):
            l2 = l.replace('Setting & ', 'Setting & AUROC & $p_\\text{BH}$ & ', 1)
            new.append(l2.replace(' & Mean \\\\', ' & (4 predictors) \\\\'))
        elif re.match(r'\\multicolumn\{(10|11)\}\{l\}', l):
            k = int(re.match(r'\\multicolumn\{(\d+)\}', l).group(1))
            new.append(l.replace(f'\\multicolumn{{{k}}}{{l}}', f'\\multicolumn{{{k + 2}}}{{l}}', 1))
        elif l.startswith('\\multicolumn{9}{l}{Image settings, best minus worst'):
            new.append(l.replace('\\multicolumn{9}{l}', '\\multicolumn{11}{l}', 1))
        elif is_row(l):
            c = cells(l)
            s = c[0].replace('\\&', '&')
            if task == 'pa' and s in NM_PA:
                ins = ['n/m', 'n/m']
            else:
                a, q = cv[(s, task)]
                ins = [f'{a:.2f}', fmt_p(q)]
            new.append(' & '.join([c[0]] + ins + c[1:]) + ' \\\\')
        elif l.startswith('% Generated by rebuttal/build_main_tables.py'):
            new.append(l + ' ClinVar column (within-gene AUROC, BH over all settings of the task, all available variants) added by '
                       'scripts/paper_build/layout_tables.py (issue #39).')
        else:
            new.append(l)
    ro = [cells(l) for l in old if is_row(l)]
    rn = [cells(l) for l in new if is_row(l)]
    assert len(ro) == len(rn)
    for a, b in zip(ro, rn):
        assert b[:1] + b[3:] == a, (name, a[0])   # every former cell unchanged
    path.write_text('\n'.join(new))
    log.append(f'{name}: ClinVar column added to {len(rn)} rows, {sum(len(a) - 1 for a in ro)} former cells unchanged')


add_clinvar('table2auc-xgb-main.tex', 'xgb')
add_clinvar('table2auc-xgb-all.tex', 'xgb')
add_clinvar('table2auc-pa-all.tex', 'pa')

assert not any(r['predictor'] == 'clinvar' for r in t2csv), 'table2auc.csv already has ClinVar rows'
with open(FIG / 'table2auc.csv', 'w', newline='') as fh:
    wr = csv.writer(fh)
    wr.writerow(['setting', 'task', 'predictor', 'within_gene_AUROC', 'q_BH'])
    for (s, t), (a, q) in cv.items():
        wr.writerow([s, t, 'clinvar', a, q])
    for r in t2csv:
        wr.writerow([r['setting'], r['task'], r['predictor'], r['within_gene_AUROC'], r['q_BH']])
log.append(f'table2auc.csv: {len(cv)} ClinVar rows added before the {len(t2csv)} predictor rows')
(FIG / 'layout-check.txt').write_text('\n'.join(log) + '\n')
print('\n'.join(log))
