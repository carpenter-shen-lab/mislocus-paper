"""Gene-bootstrap CIs for the within-gene AUROC of each setting's score against the four sequence-based predictors.

Within-gene (stratified) AUROC pools pathogenic-vs-benign score comparisons within genes (ties 1/2), complete pairs,
coarse labels, exactly as the #28/#33 gene-balanced reports (the script checks it reproduces the published values).
2,000 bootstrap draws over genes (seed 0), shared across settings and predictors, so differences are paired.
Writes figures/rebuttal_v2/predictor-auroc-boot.tex and .csv.
Run with the MisLocus-rebuttal pixi env:
  <worktree>/.pixi/envs/default/bin/python rebuttal/build_predictor_bootstrap.py
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import csv, os
from collections import Counter
import numpy as np
import polars as pl

W = WORK + ''
P = W + 'mislocus_preprint/figures/rebuttal_v2/'
t1 = list(csv.DictReader(open(P + 'table1.csv')))
name = {(r['representation'], r['channel']): ('Intensity context' if r['setting'] == 'Morphology-only' else r['setting']) for r in t1}
name[('subcell_finetuned_rbg_vit_s42', 'EMBED')] = 'SC ft 3ch/ViT'
name[('subcell_finetuned_bg_vit_s42', 'EMBED')] = 'SC ft 2ch/ViT'
NEW = ['SC ft 3ch/ViT', 'SC ft 2ch/ViT']
R37 = W + 'runs/issue-37/comparison-mae/all-genes/'   # #37 fine-tuned MAE 3ch/2ch, once compare_mae.sh has finished
HAS37 = os.path.isfile(R37 + 'table/standard.csv')
if HAS37:
    name[('subcell_finetuned_rbg_mae_s42', 'EMBED')] = 'SC ft 3ch/MAE'
    name[('subcell_finetuned_bg_mae_s42', 'EMBED')] = 'SC ft 2ch/MAE'
    NEW += ['SC ft 3ch/MAE', 'SC ft 2ch/MAE']
PRED = ['alphamissense', 'esm1b', 'revel', 'mutpred']
ALL = PRED + ['clinvar']
B = 2000
rng = np.random.default_rng(0)

COHORT = os.environ.get('MISLOCUS_CLINICAL_COHORT', 'any_available')   # all available variants (complete_pair_any: earlier analysis)
ref = {}
if COHORT == 'any_available':   # the all-variant recomputation (scripts/paper_build/clinical_allvariants.py) is the reference
    for r in csv.DictReader(open(W + 'runs/issue-39/clinical-allvariants/within.csv')):
        if r['tier'] == 'coarse' and r['stratified_AUROC']:
            ref[(r['representation'], r['channel'], r['task'], r['predictor'])] = float(r['stratified_AUROC'])
for r in (csv.DictReader(open(W + 'runs/issue-28/reports/main/gene-balanced/clinical-within-gene.csv')) if COHORT == 'complete_pair_any' else []):
    if r['tier'] == 'coarse' and r['cohort'] == 'ANY_complete_pair' and r['stratified_AUROC']:
        ref[(r['representation'], r['channel'], r['task'], r['predictor'])] = float(r['stratified_AUROC'])
for src in ([W + 'runs/issue-33/comparison/all-genes/'] + ([R37] if HAS37 else [])) if COHORT == 'complete_pair_any' else []:   # the new rows are checked as well
    for r in csv.DictReader(open(src + 'gene-balanced/clinical-within-gene.csv')):
        if (r['tier'] == 'coarse' and r['cohort'] == 'ANY_complete_pair' and r['stratified_AUROC']
                and name.get((r['representation'], r['channel'])) in NEW):
            ref[(r['representation'], r['channel'], r['task'], r['predictor'])] = float(r['stratified_AUROC'])


def ci(x):
    return np.percentile(x, [2.5, 97.5])


OUT = {}
for task in ('xgb', 'pa'):
    frames = [pl.read_parquet(W + f'runs/issue-28/reports/main/{task}/clinical-alleles.parquet'),
              pl.read_parquet(W + f'runs/issue-33/comparison/all-genes/{task}/clinical-alleles.parquet')
              .filter(pl.col('representation').str.ends_with('_s42'))]
    if HAS37:
        frames.append(pl.read_parquet(R37 + f'{task}/clinical-alleles.parquet').filter(pl.col('representation').str.ends_with('_mae_s42')))
    d = pl.concat([f.select('representation', 'channel', 'allele', 'mean_score', 'cohort', 'predictor', 'coarse_label') for f in frames])
    d = d.filter((pl.col('cohort') == COHORT) & pl.col('coarse_label').is_in(['Pathogenic', 'Benign'])
                 & pl.col('mean_score').is_not_null()).with_columns(gene=pl.col('allele').str.split('_').list.first())
    settings = [k for k in name if d.filter((pl.col('representation') == k[0]) & (pl.col('channel') == k[1])).height > 0]
    if task == 'pa':
        settings = [k for k in settings if name[k] != 'Intensity GFP']   # single feature: retrieval not meaningful
    genes = sorted(d['gene'].unique().to_list()); gi = {g: i for i, g in enumerate(genes)}
    num = np.zeros((len(settings), len(ALL), len(genes))); den = np.zeros_like(num)
    for si, k in enumerate(settings):
        ds = d.filter((pl.col('representation') == k[0]) & (pl.col('channel') == k[1]))
        for pi, p in enumerate(ALL):
            for (g,), grp in ds.filter(pl.col('predictor') == p).group_by(['gene']):
                pos = grp.filter(pl.col('coarse_label') == 'Pathogenic')['mean_score'].to_numpy()
                neg = grp.filter(pl.col('coarse_label') == 'Benign')['mean_score'].to_numpy()
                if len(pos) and len(neg):
                    diff = pos[:, None] - neg[None, :]
                    num[si, pi, gi[g]] = (diff > 0).sum() + 0.5 * (diff == 0).sum(); den[si, pi, gi[g]] = diff.size
    obs = num.sum(2) / den.sum(2)
    chk = [abs(obs[si, ALL.index(p)] - ref[(k[0], k[1], task, p)]) for si, k in enumerate(settings) for p in ALL if (k[0], k[1], task, p) in ref]
    assert max(chk) < 1e-12, max(chk)
    G = len(genes); bmean = np.zeros((B, len(settings)))
    for b in range(B):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        bmean[b] = ((num * w).sum(2) / np.maximum((den * w).sum(2), 1e-12))[:, :4].mean(1)
    m = obs[:, :4].mean(1)
    img = [i for i, k in enumerate(settings) if not name[k].startswith(('Intensity', 'Cell count'))]
    top = max(img, key=lambda i: m[i])
    rows = {}
    for i, k in enumerate(settings):
        lo, hi = ci(bmean[:, i]); dl, dh = ci(bmean[:, i] - bmean[:, top])
        rows[name[k]] = (m[i], lo, hi, m[i] - m[top], dl, dh, i == top)
    sp = bmean[:, img].max(1) - bmean[:, img].min(1)
    tops = Counter((-bmean[:, img]).argsort(1)[:, 0])
    OUT[task] = dict(rows=rows, spread=m[img].max() - m[img].min(), spread_ci=ci(sp), genes=G, checked=len(chk),
                     ptop={name[settings[img[j]]]: v / B for j, v in tops.most_common(4)},
                     ptop_all={name[settings[img[j]]]: v / B for j, v in tops.most_common()})
    print(task, 'settings', len(settings), 'image', len(img), 'genes', G, 'checked', len(chk), 'spread', round(OUT[task]['spread'], 3), np.round(OUT[task]['spread_ci'], 3), OUT[task]['ptop'])

# ---------------------------------------------------------------- table
order = []
for r in t1:
    order.append((r['group'], name[(r['representation'], r['channel'])]))
    if r['setting'] == 'SC ft/MAE':
        order += [('adapted', n) for n in NEW]
GROUPS = [('adapted', 'Adapted (trained or fine-tuned on MisLocus images)'),
          ('frozen', 'Frozen (pretrained or engineered, no MisLocus training)'), ('baseline', 'Trivial baselines')]


def cells(task, s):
    r = OUT[task]['rows'].get(s)
    if r is None:
        return ['n/m', 'n/m'] if task == 'pa' and s == 'Intensity GFP' else ['--', '--']
    m, lo, hi, d, dl, dh, best = r
    return [f'{m:.3f} [{lo:.3f}, {hi:.3f}]', 'best' if best else f'${d:+.3f}$ [${dl:+.3f}$, ${dh:+.3f}$]']


BS = '\\\\'
L = ['% Generated by rebuttal/build_predictor_bootstrap.py (gene bootstrap, 2000 draws, seed 0).',
     r'\begingroup', r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{l|ll|ll}', r'\toprule',
     r' & \multicolumn{2}{c|}{Supervised (XGBoost)} & \multicolumn{2}{c}{Unsupervised retrieval (PA)} ' + BS,
     r'Setting & Mean AUROC [CI] & Difference to best [CI] & Mean AUROC [CI] & Difference to best [CI] ' + BS]
for g, title in GROUPS:
    L += [r'\midrule', r'\multicolumn{5}{l}{\textit{' + title + '}} ' + BS]
    for gg, s in order:
        if gg == g:
            L.append(' & '.join([s] + cells('xgb', s) + cells('pa', s)) + ' ' + BS)
sx, sp_ = OUT['xgb'], OUT['pa']
L += [r'\midrule',
      r'Image settings, best minus worst & \multicolumn{2}{l|}{' + f"{sx['spread']:.3f} [{sx['spread_ci'][0]:.3f}, {sx['spread_ci'][1]:.3f}]" + r'} & \multicolumn{2}{l}{'
      + f"{sp_['spread']:.3f} [{sp_['spread_ci'][0]:.3f}, {sp_['spread_ci'][1]:.3f}]" + '} ' + BS,
      r'\bottomrule', r'\end{tabular}', r'\endgroup']
open(P + 'predictor-auroc-boot.tex', 'w').write('\n'.join(L) + '\n')
with open(P + 'predictor-auroc-boot.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['task', 'setting', 'mean_auroc', 'lo', 'hi', 'diff_to_best', 'diff_lo', 'diff_hi', 'is_best'])
    for t in OUT:
        for s, r in OUT[t]['rows'].items():
            w.writerow([t, s, *r])
# summary of the bootstrap: spread of the image settings (best minus worst mean AUROC) with its CI, and the share of draws in
# which each image setting is the top one (all settings with a share > 0); the source of the caption facts (issue #39)
with open(P + 'predictor-auroc-boot-summary.csv', 'w', newline='') as fh:
    w = csv.writer(fh); w.writerow(['task', 'quantity', 'setting', 'value', 'lo', 'hi', 'n_boot', 'genes'])
    for t in OUT:
        w.writerow([t, 'spread_best_minus_worst', '', OUT[t]['spread'], *OUT[t]['spread_ci'], B, OUT[t]['genes']])
        for s, v in OUT[t]['ptop_all'].items():
            w.writerow([t, 'share_top_image_setting', s, v, '', '', B, OUT[t]['genes']])
