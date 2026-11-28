"""Build main-text and appendix versions of Table 1 (profile) and Table 2 (predictors).

Changes against the generated issue #28 tables (which are left untouched):
  * adds fine-tuned three-channel (AGP, DNA, GFP) and two-channel (DNA, GFP) SubCell ViT from issue #33
    (same pipeline, all genes, seed 42);
  * main-text tables drop DINOv3 ViT-B (kept in the appendix versions).
Table 2 BH q-values are recomputed per task x predictor over all scored settings including the new ones.
The issue #28 PA family has one more test than rows in table2.csv (a degenerate setting); it is kept as p = 1,
which reproduces the published q-values exactly.

Outputs (figures/rebuttal_v2/): table1-profile-main.tex, table1-profile-all.tex, table2-xgb-main.tex, table2-xgb-all.tex, table2-pa-all.tex
"""
import csv, math, os
import sys as _sys, pathlib as _pl  # paper/paths.py: legacy roots and the build folder
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK as _WORK, FIG as _FIG  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
D = str(_FIG)
R33 = os.fspath(_WORK + 'runs/issue-33/comparison/all-genes')
AFTER = 'SC ft/MAE'                      # insert the new rows after this one
DROP_MAIN = {'DINOv3 ViT-B ALL', 'DINOv3 ViT-B GFP'}
MAIN_NEW = {'SC ft 3ch/ViT', 'SC ft 2ch/ViT'}   # table2-xgb-main (not in the paper) keeps the #33 rows; the appendix versions list all
# Main-text Table 1 (table1-profile-main) and Table 2 (table2auc-xgb-main): every setting except DINOv3 ViT-B and the well-level
# cell count, 23 rows (2026-11-18; 15 rows from 2026-11-17). Values are those of the all-settings tables; Table 2 q-values stay
# BH-corrected over all settings.
MAIN_DROP = DROP_MAIN | {'Cell count (well)'}
N_MAIN = 23
RENAME = {'Morphology-only': 'Intensity context'}   # the baseline is context-stain (DNA, AGP, Mito) intensity
PREDICTORS = [('alphamissense', 'AlphaMissense'), ('esm1b', 'ESM-1b'), ('revel', 'REVEL'), ('mutpred', 'MutPred2')]
EXTRA_NULL_TESTS = {'xgb': 0, 'pa': 1}

# New settings in display order: (representation, name, report dir). #33 fine-tuned ViT 3ch/2ch, #37 fine-tuned MAE 3ch/2ch
# (the MAE rows once runs/issue-37/comparison-mae has finished). Table 1 rows are built from <report dir>/../table/standard.csv
# (compare.sh / compare_mae.sh post tables: same columns and rounding as rebuttal/build_table1_profile.py); the ViT rows
# reproduce the strings published before (LEGACY_T1).
R37 = os.fspath(_WORK + 'runs/issue-37/comparison-mae/all-genes')
NEW = [('subcell_finetuned_rbg_vit_s42', 'SC ft 3ch/ViT', R33), ('subcell_finetuned_bg_vit_s42', 'SC ft 2ch/ViT', R33)]
if os.path.isfile(os.path.join(R37, 'table', 'standard.csv')):
    NEW += [('subcell_finetuned_rbg_mae_s42', 'SC ft 3ch/MAE', R37), ('subcell_finetuned_bg_mae_s42', 'SC ft 2ch/MAE', R37)]
LEGACY_T1 = {
    'SC ft 3ch/ViT': r' & 0.072 (5) & 0.91 [0.81, 1.00] & 0.66 & 0.74$^{*}$ & 0.772 [0.751, 0.794] & 27 (4.2)'
                     r' & 0.85 [0.69, 1.00] & 0.59 & 0.67$^{*}$ & 0.366 [0.314, 0.420] & 27 (6.1) \\',
    'SC ft 2ch/ViT': r' & 0.061 (5) & 0.92 [0.82, 1.00] & 0.73 & 0.75$^{*}$ & 0.752 [0.732, 0.775] & 38 (4.2)'
                     r' & 0.86 [0.70, 1.00] & 0.52 & 0.68$^{*}$ & 0.401 [0.349, 0.454] & 34 (6.8) \\',
}


CLINICAL_COHORT = os.environ.get('MISLOCUS_CLINICAL_COHORT', 'any_available')   # all available variants (complete_pair_any: earlier analysis)
ALLV = os.fspath(_WORK + 'runs/issue-39/clinical-allvariants/within.csv')   # scripts/paper_build/clinical_allvariants.py


def within_rows(paths):
    """Within-gene clinical/predictor rows (coarse labels) of the chosen cohort: the reports' ANY_complete_pair rows, or the
    all-variant recomputation (one file for the #28 settings and the new rows)."""
    if CLINICAL_COHORT == 'any_available':
        for r in csv.DictReader(open(ALLV)):
            if r['tier'] == 'coarse' and r['stratified_AUROC']:
                yield r
        return
    for path, reps in paths:
        for r in csv.DictReader(open(path)):
            if r['tier'] == 'coarse' and r['cohort'] == 'ANY_complete_pair' and r['stratified_AUROC'] and (reps is None or r['representation'] in reps):
                yield r


def clinvar_q(task):
    """BH q of the within-gene ClinVar permutation p (complete pairs, coarse labels) over all settings: the #28 settings and the
    new rows, as the ClinVar star of Table 1 (* = BH q < 0.05)."""
    rows = {}
    paths = [(os.fspath(_WORK + 'runs/issue-28/reports/main/gene-balanced/clinical-within-gene.csv'), None)]
    paths += [(os.path.join(src, 'gene-balanced', 'clinical-within-gene.csv'), {rep for rep, _, s_ in NEW if s_ == src}) for src in sorted({s_ for _, _, s_ in NEW})]
    for r in within_rows(paths):
        if r['task'] == task and r['predictor'] == 'clinvar':
            rows[(r['representation'], r['channel'])] = float(r['stratified_AUROC_perm_p'])
    keys, p = list(rows), [rows[k] for k in rows]
    n, order, q, m = len(p), sorted(range(len(p)), key=lambda i: p[i]), [0.0] * len(p), 1.0
    for k in range(n - 1, -1, -1):   # Benjamini-Hochberg, as bh() below
        i = order[k]; m = min(m, p[i] * n / (k + 1)); q[i] = m
    return dict(zip(keys, q))


def clinvar_auc(task, rep):
    """Within-gene ClinVar AUROC of a new row in the chosen cohort."""
    return next(float(r['stratified_AUROC']) for r in within_rows([]) if r['task'] == task and r['predictor'] == 'clinvar' and r['representation'] == rep)


def t1_row(rep, src):
    r = next(x for x in csv.DictReader(open(os.path.join(src, 'table', 'standard.csv'))) if x['representation'] == rep)
    v = lambda k, d=2: f'{float(r[k]):.{d}f}'
    out = [f"{float(r['hpa_mean']):.3f} ({r['hpa_significant']})"]
    for t in ('xgb', 'pa'):
        # BH q over all settings (a bound p < 0.05/25 used before left out ft 2ch/MAE PA, p = 0.002, q = 0.004)
        star = '$^{*}$' if clinvar_q(t)[(rep, 'EMBED')] < 0.05 else ''
        out += [f"{v(t + '_L0_AUROC')} [{v(t + '_L0_AUROC_lo')}, {v(t + '_L0_AUROC_hi')}]", v(t + '_L0_AP'),
                (f'{clinvar_auc(t, rep):.2f}' if CLINICAL_COHORT == 'any_available' else v(t + '_clinvar_within_weighted_table1')) + star,
                f"{v(t + '_score_gb', 3)} [{v(t + '_score_gb_lo', 3)}, {v(t + '_score_gb_hi', 3)}]",
                f"{100 * int(r[t + '_hits']) / int(r[t + '_n']):.0f} ({100 * float(r[t + '_control_hit_rate']):.1f})"]
    return ' & ' + ' & '.join(out) + ' \\\\'


T1NEW = {n: t1_row(rep, src) for rep, n, src in NEW}
for n, row in LEGACY_T1.items():   # the published complete-pair rows (all-variant ClinVar differs by design)
    assert CLINICAL_COHORT != 'complete_pair_any' or T1NEW[n] == row, (n, T1NEW[n], row)


def fmt_p(p, cap=1e-8):  # as scripts/rebuttal_l/paper_tables.py
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return '--'
    if p < cap:
        return f'$<10^{{-{round(-math.log10(cap))}}}$'
    if p < 0.001:
        m, e = f'{p:.1e}'.split('e')
        return f'${m}\\times10^{{-{int(e[1:])}}}$'
    return f'{p:.3f}'


def bh(ps):
    n = len(ps); order = sorted(range(n), key=lambda i: ps[i]); q = [0.0] * n; m = 1.0
    for k in range(n - 1, -1, -1):
        i = order[k]; m = min(m, ps[i] * n / (k + 1)); q[i] = m
    return q


# ---------------------------------------------------------------- Table 1
lines = open(os.path.join(D, 'table1-profile.tex')).read().split('\n')
out_all, out_main = [], []
for l in lines:
    name = l.split(' & ')[0]
    if name in RENAME:
        l = RENAME[name] + l[len(name):]
    out_all.append(l); out_main.append(l) if name not in MAIN_DROP else None
    if name == AFTER:
        for _, n, _src in NEW:
            out_all.append(n + T1NEW[n])
            if n not in MAIN_DROP:
                out_main.append(n + T1NEW[n])
hdr = '% Generated by rebuttal/build_main_tables.py from table1-profile.tex and issue #33/#37 (fine-tuned 3ch and 2ch ViT and MAE).'
open(os.path.join(D, 'table1-profile-all.tex'), 'w').write(hdr + '\n' + '\n'.join(out_all))
NOT_MAIN = {n for _, n, _ in NEW if n not in MAIN_NEW}
MAIN_HDR = lambda h: h.replace('#33/#37 (fine-tuned 3ch and 2ch ViT and MAE)', '#33 (fine-tuned 3ch and 2ch ViT)').replace('(#28, #33, #37)', '(#28, #33)')
open(os.path.join(D, 'table1-profile-main.tex'), 'w').write(f'% Generated by rebuttal/build_main_tables.py from table1-profile.tex. Main-text subset of {N_MAIN} rows; all settings (#28, #33, #37): table1-profile-all.\n' + '\n'.join(out_main))

# ---------------------------------------------------------------- Table 2
rows = list(csv.DictReader(open(os.path.join(D, 'table2.csv'))))
SRCS = sorted({src for _, _, src in NEW})
bs = {(r['representation'], r['task'], r['predictor']): r for src in SRCS for t in ('xgb', 'pa')
      for r in csv.DictReader(open(os.path.join(src, t, 'binary-statistics.csv'))) if r['cohort'] == 'complete_pair_any'}
wg = {(r['representation'], r['task'], r['predictor']): r for src in SRCS
      for r in csv.DictReader(open(os.path.join(src, 'gene-balanced', 'clinical-within-gene.csv')))
      if r['tier'] == 'coarse' and r['cohort'] == 'ANY_complete_pair'}
new = []
for task in ('xgb', 'pa'):
    for rep, name, _ in NEW:
        for pred, _ in PREDICTORS:
            b, w = bs[(rep, task, pred)], wg[(rep, task, pred)]
            new.append(dict(group='adapted', setting=name, task=task, predictor=pred, F1=float(b['F1']),
                            fisher_p=float(b['fisher_p']), within_p=float(w['within_TP_perm_p'])))
for r in rows:
    r['setting'] = RENAME.get(r['setting'], r['setting'])
    r['F1'] = float(r['F1']); r['fisher_p'] = float(r['fisher_p']); r['within_p'] = float(r['within_p'])

# check: recomputing q without the new row reproduces the published values. Only possible while table2.csv holds the whole
# #28 report family: since 2026-11-18 build_paper_items leaves out registry.EXCLUDED_SETTINGS (DINOv3 ViT-B), whose p-values
# are in the reports' family but not in table2.csv, so the stored q cannot be reproduced from the remaining rows (the q below
# are recomputed over the paper's settings).
import sys as _sys
_sys.path.insert(0, os.environ.get('MISLOCUS_REBUTTAL_L', os.path.join(HERE, '..', '..', 'scripts', 'rebuttal_l')))
import registry as _R  # noqa: E402
for task in ('xgb', 'pa') if not _R.EXCLUDED_SETTINGS else ():
    for pred, _ in PREDICTORS:
        fam = [r for r in rows if r['task'] == task and r['predictor'] == pred]
        for col, qc in (('fisher_p', 'fisher_q'), ('within_p', 'within_q')):
            q = bh([r[col] for r in fam] + [1.0] * EXTRA_NULL_TESTS[task])
            assert all(abs(a - float(r[qc])) <= 1e-9 * max(1e-300, float(r[qc])) for a, r in zip(q, fam)), (task, pred, col)

allrows = []
for r in rows:
    allrows.append(r)
    if r['setting'] == AFTER and r['predictor'] == PREDICTORS[-1][0]:
        allrows += [n for n in new if n['task'] == r['task']]
for task in ('xgb', 'pa'):
    for pred, _ in PREDICTORS:
        fam = [r for r in allrows if r['task'] == task and r['predictor'] == pred]
        for col, qc in (('fisher_p', 'fisher_q'), ('within_p', 'within_q')):
            for r, q in zip(fam, bh([r[col] for r in fam] + [1.0] * EXTRA_NULL_TESTS[task])):
                r[qc] = q

GROUPS = [('adapted', 'Adapted (trained or fine-tuned on MisLocus images)'), ('frozen', 'Frozen (pretrained or engineered, no MisLocus training)'), ('baseline', 'Trivial baselines')]


def tex(task, drop=()):
    sub = [r for r in allrows if r['task'] == task and r['setting'] not in drop]
    settings = []
    for r in sub:
        if (r['group'], r['setting']) not in settings:
            settings.append((r['group'], r['setting']))
    head = [hdr if task == 'xgb' else hdr.replace('Table 1', 'Table 2'), '\\begingroup', '\\setlength{\\tabcolsep}{3pt}',
            '\\begin{tabular}{l|rrr|rrr|rrr|rrr}', '\\toprule',
            ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c{"|" if i < 3 else ""}}}{{{lab}}}' for i, (_, lab) in enumerate(PREDICTORS)) + ' \\\\',
            ' '.join(f'\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}' for i in range(4)),
            'Setting & ' + ' & '.join(['$F_1$ & $p_\\text{BH}$ & within $p_\\text{BH}$'] * 4) + ' \\\\']
    body = []
    for g, title in GROUPS:
        names = [s for gg, s in settings if gg == g]
        if not names:
            continue
        body += ['\\midrule', f'\\multicolumn{{13}}{{l}}{{\\textit{{{title}}}}} \\\\']
        for s in names:
            cells = [s.replace('&', '\\&')]
            for pred, _ in PREDICTORS:
                x = next(r for r in sub if r['setting'] == s and r['predictor'] == pred)
                cells += [f"{x['F1']:.3f}", fmt_p(x['fisher_q']), fmt_p(x['within_q'])]
            body.append(' & '.join(cells) + ' \\\\')
    return '\n'.join(head + body + ['\\bottomrule', '\\end{tabular}', '\\endgroup']) + '\n'


hdr = '% Generated by rebuttal/build_main_tables.py from table2.csv and issue #33/#37 (fine-tuned 3ch and 2ch ViT and MAE); BH recomputed.'
open(os.path.join(D, 'table2-xgb-main.tex'), 'w').write(MAIN_HDR(tex('xgb', DROP_MAIN | NOT_MAIN)))
open(os.path.join(D, 'table2-pa-all.tex'), 'w').write(tex('pa'))
open(os.path.join(D, 'table2-xgb-all.tex'), 'w').write(tex('xgb'))

for task in ('xgb', 'pa'):
    for s in sorted({r['setting'] for r in allrows if r['task'] == task}):
        f1 = [r['F1'] for r in allrows if r['task'] == task and r['setting'] == s]
        print(task, f'{s:22s}', f'{sum(f1) / 4:.3f}')


# ---------------------------------------------------------------- Table 2 (score-based): within-gene AUROC vs predictor labels
# Same statistic as the ClinVar column of Table 1: within-gene (stratified) AUROC of the continuous score against the
# predictor's binarized labels, all available variants (CLINICAL_COHORT; complete pairs = ANY_complete_pair before 2026-11-17),
# coarse tier, within-gene label permutation p.
# BH across all settings per task x predictor. Sources: issue #28 and #33 gene-balanced reports.
R28 = os.fspath(_WORK + 'runs/issue-28/reports/main/gene-balanced/clinical-within-gene.csv')
t1rows = list(csv.DictReader(open(os.path.join(D, 'table1.csv'))))
order = []
for r in t1rows:
    order.append((r['group'], RENAME.get(r['setting'], r['setting']), r['representation'], r['channel']))
    if r['setting'] == AFTER:
        order += [('adapted', n, rep, 'EMBED') for rep, n, _ in NEW]
wg_all = {}
for r in within_rows([(R28, None)] + [(os.path.join(src, 'gene-balanced', 'clinical-within-gene.csv'), {rep for rep, _, s_ in NEW if s_ == src}) for src in SRCS]):
    wg_all[(r['representation'], r['channel'], r['task'], r['predictor'])] = (float(r['stratified_AUROC']), float(r['stratified_AUROC_perm_p']))
NM_PA = {'Intensity GFP'}   # single feature: retrieval not meaningful
auc = {}
for task in ('xgb', 'pa'):
    for pred, _ in PREDICTORS:
        fam = [(s, wg_all[(rep, ch, task, pred)]) for g, s, rep, ch in order
               if (rep, ch, task, pred) in wg_all and not (task == 'pa' and s in NM_PA)]
        for (s, (a, p)), q in zip(fam, bh([p for _, (a, p) in fam])):
            auc[(s, task, pred)] = (a, q)


def tex_auc(task, drop=()):
    rows_ = [(g, s) for g, s, rep, ch in order if s not in drop and
             ((s, task, PREDICTORS[0][0]) in auc or (task == 'pa' and s in NM_PA))]
    head = ['% Generated by rebuttal/build_main_tables.py: within-gene AUROC of the score vs predictor labels (#28, #33, #37); BH across settings.',
            '\\begingroup', '\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{l|rr|rr|rr|rr|r}', '\\toprule',
            ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c|}}{{{lab}}}' for _, lab in PREDICTORS) + ' & \\\\',
            ' '.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(4)),
            'Setting & ' + ' & '.join(['AUROC & $p_\\text{BH}$'] * 4) + ' & Mean \\\\']
    body = []
    for g, title in GROUPS:
        names = [s for gg, s in rows_ if gg == g]
        if not names:
            continue
        body += ['\\midrule', f'\\multicolumn{{10}}{{l}}{{\\textit{{{title}}}}} \\\\']
        for s in names:
            if task == 'pa' and s in NM_PA:
                body.append(s + ' & ' + ' & '.join(['n/m'] * 9) + ' \\\\'); continue
            v = [auc[(s, task, p)] for p, _ in PREDICTORS]
            body.append(' & '.join([s.replace('&', '\\&')] + [c for a, q in v for c in (f'{a:.2f}', fmt_p(q))] + [f'{sum(a for a, _ in v) / 4:.2f}']) + ' \\\\')
    return '\n'.join(head + body + ['\\bottomrule', '\\end{tabular}', '\\endgroup']) + '\n'


open(os.path.join(D, 'table2auc-xgb-main.tex'), 'w').write(tex_auc('xgb', MAIN_DROP).replace(' (#28, #33, #37); BH across settings.', '; BH across settings.', 1).replace('BH across settings.', f'BH across all settings (#28, #33, #37); main-text subset of {N_MAIN} rows (all settings: table2auc-xgb-all).', 1))
open(os.path.join(D, 'table2auc-xgb-all.tex'), 'w').write(tex_auc('xgb'))
open(os.path.join(D, 'table2auc-pa-all.tex'), 'w').write(tex_auc('pa'))
with open(os.path.join(D, 'table2auc.csv'), 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['setting', 'task', 'predictor', 'within_gene_AUROC', 'q_BH'])
    for (s, t, p), (a, q) in auc.items():
        w.writerow([s, t, p, a, q])


# ---------------------------------------------------------------- expert-label table (Appendix): add the #33 rows
# supp-lacoste.tex (issue #28) lacks the fine-tuned 3ch/2ch ViT. Rows are built from the #33 all-genes label metrics
# (L0_author, any_available), with the same columns and rounding; check: the #33 copy of the released 4ch ViT reproduces
# the published SC ft/ViT row exactly.
LM = os.path.join(R33, 'label-metrics', 'label-metrics.csv')
lm = {(r['task'], r['representation']): r for src in [R33] + [x for x in SRCS if x != R33]
      for r in csv.DictReader(open(os.path.join(src, 'label-metrics', 'label-metrics.csv')))
      if r['cohort'] == 'any_available' and r['tier'] == 'L0_author'}


def lac_cells(r):
    tp, fp = int(float(r['TP'])), int(float(r['FP']))
    return [f'{tp}/{int(float(r["n_pos"]))}', f'{fp}/{int(float(r["n_neg"]))}', f'{float(r["precision"]):.2f}',
            f'{float(r["AUROC"]):.2f} [{float(r["AUROC_lo"]):.2f}, {float(r["AUROC_hi"]):.2f}]', f'{float(r["AP"]):.2f}']


lac_lines = open(os.path.join(D, 'supp-lacoste.tex')).read().split('\n')
check = 'SC ft/ViT & ' + ' & '.join(lac_cells(lm[('xgb', 'subcell_finetuned_vit')]) + lac_cells(lm[('pa', 'subcell_finetuned_vit')])) + ' \\\\'
assert check in lac_lines, ('#33 does not reproduce the published SC ft/ViT expert row', check)
out = []
for l in lac_lines:
    out.append(l)
    if l.startswith(AFTER + ' & '):
        for rep, n, _ in NEW:
            out.append(n + ' & ' + ' & '.join(lac_cells(lm[('xgb', rep)]) + lac_cells(lm[('pa', rep)])) + ' \\\\')
out[0] = '% Generated by rebuttal/build_main_tables.py from supp-lacoste.tex and issue #33/#37 (fine-tuned 3ch and 2ch ViT and MAE).'
open(os.path.join(D, 'supp-lacoste-all.tex'), 'w').write('\n'.join(out))
