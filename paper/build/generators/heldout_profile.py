"""Held-out-gene evaluation profile: every setting on the 162 variants of the 24 held-out genes (protocol v2, any_available).

Per task (XGB, PA) and setting:
  score      gene-balanced mean score over held-out genes (PA mAP_norm floored at 0 per variant)
  expert     AUROC vs Lacoste L0 calls on held-out genes (9 pos / 11 neg)
  human      AUROC [gene-bootstrap 95% CI, 1000 draws, seed 0] and AP vs blinded labels (clear relocalization; unsure excluded)
  hits       Sidak hit rate (%), and recall / precision of hits vs blinded labels
  clinvar    gene-balanced within-gene AUROC (mean of per-gene P/LP vs B/LB AUROCs), informative genes, within-gene permutation p (2000)
Rows: released settings (issue #28 v2 reports) and models retrained without the held-out genes (issue #3).
Usage: python heldout_profile.py <out_dir>
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import csv, os, sys
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score, average_precision_score

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
W = WORK + ''
REP = W + 'runs/issue-28/reports/main/'
LAB = W + 'runs/issue-5/labels-frozen-2026-11-10-v2/localization_labels.csv'
# Blinded labels of the rated held-out variants (labels/blinded_majority.csv: majority of three raters, empty without a
# majority). Same universe and labels as the original three-rater answer files; individual answers are not released, so
# only LABELS=majority3 (the paper's labels) is available.
if os.environ.get('LABELS', 'majority3') != 'majority3':
    raise SystemExit('LABELS other than majority3 need the individual rater answers, which are not released')
_bm = pl.read_csv(os.path.join(os.environ['MISLOCUS_DATA'], 'labels/blinded_majority.csv'))
held = set(_bm['allele'].to_list())
genes_held = set(_bm['gene'].to_list())
human = _bm.drop_nulls('mislocalized_majority3').select('allele', pl.col('mislocalized_majority3').cast(pl.Int8).alias('human')).sort('allele')
T1 = W + 'mislocus_preprint/figures/rebuttal_v2/table1.unclipped-pa.csv'

expert = pl.read_csv(LAB).select('allele', 'L0_author').drop_nulls()
cl = pl.read_parquet(REP + 'xgb/clinical-alleles.parquet').filter(pl.col('predictor') == 'clinvar').select('allele', 'coarse_label').unique('allele', maintain_order=True).sort('allele')
cl = cl.filter(pl.col('coarse_label').is_in(['Pathogenic', 'Benign'])).select('allele', (pl.col('coarse_label') == 'Pathogenic').cast(pl.Int8).alias('path'))


def gene_of(a):
    return a.split('_')[0]


def within_auc(df, perm=2000, seed=0):
    d = df.drop_nulls(['score', 'path'])
    num = den = 0.0; groups = []
    for g, sub in sorted(d.group_by('gene'), key=lambda kv: kv[0]):  # fixed gene order: deterministic permutations
        sub = sub.sort('allele')  # fixed row order within gene: deterministic permutations
        y = sub['path'].to_numpy(); s = sub['score'].to_numpy()
        if y.min() == y.max():
            continue
        groups.append((y, s))
    if not groups:
        return np.nan, 0, np.nan

    def stat(gs):  # gene-balanced: mean of per-gene AUROCs
        per = []
        for y, s in gs:
            p, n = s[y == 1], s[y == 0]
            diff = p[:, None] - n[None, :]
            per.append(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)
        return float(np.mean(per))
    obs = stat(groups)
    rng = np.random.default_rng(seed)
    null = np.array([stat([(rng.permutation(y), s) for y, s in groups]) for _ in range(perm)])
    return obs, len(groups), (1 + (null >= obs).sum()) / (1 + perm)


def boot_auc(df, B=1000, seed=0):
    genes = sorted(df['gene'].unique().to_list())
    by = {g: df.filter(pl.col('gene') == g) for g in genes}
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        pick = rng.integers(0, len(genes), len(genes))
        sub = pl.concat([by[genes[i]] for i in pick])
        y = sub['human'].to_numpy()
        if y.min() != y.max():
            vals.append(roc_auc_score(y, sub['score'].to_numpy()))
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def profile(task, d):
    """d: polars frame with allele, score, hit (held-out genes only)."""
    d = d.filter(pl.col('allele').is_in(list(held))).drop_nulls('score').with_columns(
        gene=pl.col('allele').map_elements(gene_of, return_dtype=pl.Utf8), hit=pl.col('hit').fill_null(False).cast(pl.Boolean))
    sc = d.with_columns(pl.col('score').clip(lower_bound=0) if task == 'pa' else pl.col('score'))
    r = dict(n=d.height, score=sc.group_by('gene').agg(pl.col('score').mean()).sort('gene')['score'].mean(), hit_rate=d['hit'].mean())
    e = d.join(expert, on='allele')
    y = e['L0_author'].to_numpy().astype(int)
    r['expert_auc'] = roc_auc_score(y, e['score'].to_numpy()) if len(set(y)) == 2 else np.nan
    r['expert_pos_called'] = int(e.filter(pl.col('L0_author') == 1)['hit'].sum()); r['expert_pos'] = int(y.sum())
    h = d.join(human, on='allele')
    y = h['human'].to_numpy(); s = h['score'].to_numpy()
    r['human_n'] = h.height; r['human_pos'] = int(y.sum())
    r['human_auc'] = roc_auc_score(y, s); r['human_ap'] = average_precision_score(y, s)
    r['human_auc_lo'], r['human_auc_hi'] = boot_auc(h)
    hh = h['hit'].to_numpy()
    r['recall'] = (hh & (y == 1)).sum() / max(y.sum(), 1); r['precision'] = (hh & (y == 1)).sum() / hh.sum() if hh.sum() else np.nan
    c = d.join(cl, on='allele')
    r['clinvar_auc'], r['clinvar_genes'], r['clinvar_p'] = within_auc(c)
    r['clinvar_n'] = c.height
    return r


rows = []
t1 = list(csv.DictReader(open(T1)))
I3 = W + 'runs/issue-3/'
# released channel-grid models (all genes) and their held-out retrains, Table 1 short names
CHANNEL_GRID = [('SC ft 3ch/ViT', W + 'runs/issue-33/comparison/all-genes/', 'subcell_finetuned_rbg_vit_s42'),
                ('SC ft 2ch/ViT', W + 'runs/issue-33/comparison/all-genes/', 'subcell_finetuned_bg_vit_s42'),
                ('SC ft 3ch/MAE', W + 'runs/issue-37/comparison-mae/all-genes/', 'subcell_finetuned_rbg_mae_s42'),
                ('SC ft 2ch/MAE', W + 'runs/issue-37/comparison-mae/all-genes/', 'subcell_finetuned_bg_mae_s42')]
RETRAINED = [('SC ft/ViT', I3 + 'comparison-v2-final/', 'holdout'), ('SC ft/MAE', I3 + 'comparison-v2-mae/', 'holdout'),
             ('SC ft 3ch/ViT', W + 'runs/issue-33/comparison/heldout/', 'ho3ch'), ('SC ft 2ch/ViT', I3 + 'comparison-v2-bg/', 'holdout2ch'),
             ('SC ft 3ch/MAE', W + 'runs/issue-37/comparison-mae/heldout/', 'ho3ch'), ('SC ft 2ch/MAE', W + 'runs/issue-37/comparison-mae/heldout/', 'ho2ch'),
             # Cytoself retrained with the released seed (43) without the held-out genes (holdout_v1_s43_r2, 2026-11-18), last as in
             # the released block. The seed-42 retraining (comparison-v2-cyto, 'holdout') is no longer used.
             ('Cytoself', I3 + 'comparison-v2-cyto-s43/', 'holdout')]
for task in ['xgb', 'pa']:
    s = pl.read_parquet(REP + f'{task}/allele_summary.parquet').filter(pl.col('cohort') == 'any_available')
    for t in t1:
        if task == 'pa' and t['setting'] == 'Intensity GFP':
            rows.append(dict(task=task, group=t['group'], setting=t['setting'], nm=True)); continue
        if t.get(f'{task}_available') not in ('True', 'true'):
            continue
        d = s.filter((pl.col('representation') == t['representation']) & (pl.col('channel') == t['channel'])).select(
            'allele', pl.col('mean_score').alias('score'), 'hit')
        if d.height == 0:
            continue
        rows.append(dict(task=task, group=t['group'], setting=t['setting'], **profile(task, d)))
        if t['setting'] == 'SC ft/MAE':  # fine-tuned channel grid, all genes (#33 ViT; #37 MAE once its reports exist)
            for name, src, rep in CHANNEL_GRID:
                if os.path.exists(src + f'{task}/allele_summary.parquet'):
                    g = pl.read_parquet(src + f'{task}/allele_summary.parquet').filter(
                        (pl.col('cohort') == 'any_available') & (pl.col('representation') == rep))
                    if g.height:
                        rows.append(dict(task=task, group='adapted', setting=name,
                                         **profile(task, g.select('allele', pl.col('mean_score').alias('score'), 'hit'))))
    for name, comp, col in RETRAINED:
        if not os.path.exists(comp + f'{task}-any_available-wide.parquet'):
            continue
        w = pl.read_parquet(comp + f'{task}-any_available-wide.parquet')
        d = w.select('allele', pl.col('score_' + col).alias('score'), pl.col('hit_' + col).alias('hit'))
        rows.append(dict(task=task, group='retrained', setting=name, **profile(task, d)))
    # the same-seed all-genes Cytoself reference (seed 42) is out with the seed-42 retraining (2026-11-18)
    print(task, 'done', flush=True)

keys = sorted({k for r in rows for k in r})
with open(os.path.join(OUT, 'heldout-profile.csv'), 'w', newline='') as fh:
    wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)


def f(x, d=2):
    return '--' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


GROUPS = [('adapted', 'Adapted, released (trained on all genes)'), ('retrained', 'Adapted, retrained without the 24 held-out genes'),
          ('retrained_ref', None), ('frozen', 'Frozen (pretrained or engineered, no MisLocus training)'), ('baseline', 'Trivial baselines')]
for task, title in [('xgb', 'XGBoost'), ('pa', 'unsupervised retrieval (PA)')]:
    L = []
    for g, gt in GROUPS:
        rr = [r for r in rows if r['task'] == task and r['group'] == g]
        if not rr:
            continue
        if gt:
            L.append('\\midrule\n\\multicolumn{8}{l}{\\textit{' + gt + '}} \\\\')
        for r in rr:
            name = r['setting'].replace('Morphology-only', 'Intensity context').replace('&', '\\&')
            if r.get('nm'):
                L.append(name + ' & ' + ' & '.join(['n/m'] * 7) + ' \\\\'); continue
            cv = '--' if np.isnan(r['clinvar_auc']) else f"{r['clinvar_auc']:.2f}{'$^{*}$' if r['clinvar_p'] < 0.05 else ''} ({r['clinvar_genes']})"
            L.append(' & '.join([name, f(r['score'], 3), f"{f(r['expert_auc'])} ({r['expert_pos_called']}/{r['expert_pos']})",
                                 f"{f(r['human_auc'])} [{f(r['human_auc_lo'])}, {f(r['human_auc_hi'])}]", f(r['human_ap']),
                                 f"{100 * r['hit_rate']:.0f}", f"{f(r['recall'])} / {f(r['precision'])}", cv]) + ' \\\\')
    tex = ('% Held-out-gene evaluation profile (' + task + '). Generated by runs/issue-34-manual/heldout_profile.py.\n'
           '\\begingroup\\small\n\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{l|lllllll}\n\\toprule\n'
           ' & & Expert & \\multicolumn{2}{c}{Blinded labels} & & Hits vs labels & ClinVar \\\\\n'
           'Setting & Score & AUROC (called) & AUROC [CI] & AP & Hits \\% & Recall / prec. & gene-balanced (genes) \\\\\n'
           + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\endgroup\n')
    open(os.path.join(OUT, f'heldout-profile-{task}.tex'), 'w').write(tex)

# Combined table (issue #39, appendix cleanup 2026-11-17): the XGBoost block unchanged, then Score, Blinded AUROC [CI] and Hits % under
# PA after a vertical rule. Same rows, order and group headers as the XGBoost table; '--' where a setting has no PA score.
L = []
for g, gt in GROUPS:
    rr = [r for r in rows if r['task'] == 'xgb' and r['group'] == g]
    if not rr:
        continue
    if gt:
        L.append('\\midrule\n\\multicolumn{11}{l}{\\textit{' + gt + '}} \\\\')
    for r in rr:
        name = r['setting'].replace('Morphology-only', 'Intensity context').replace('&', '\\&')
        if r.get('nm'):
            x = ['n/m'] * 7
        else:
            cv = '--' if np.isnan(r['clinvar_auc']) else f"{r['clinvar_auc']:.2f}{'$^{*}$' if r['clinvar_p'] < 0.05 else ''} ({r['clinvar_genes']})"
            x = [f(r['score'], 3), f"{f(r['expert_auc'])} ({r['expert_pos_called']}/{r['expert_pos']})",
                 f"{f(r['human_auc'])} [{f(r['human_auc_lo'])}, {f(r['human_auc_hi'])}]", f(r['human_ap']),
                 f"{100 * r['hit_rate']:.0f}", f"{f(r['recall'])} / {f(r['precision'])}", cv]
        p = [q for q in rows if q['task'] == 'pa' and q['group'] == g and q['setting'] == r['setting']]
        assert len(p) <= 1, (g, r['setting'])
        if not p:
            y = ['--'] * 3
        elif p[0].get('nm'):
            y = ['n/m'] * 3
        else:
            p = p[0]
            y = [f(p['score'], 3), f"{f(p['human_auc'])} [{f(p['human_auc_lo'])}, {f(p['human_auc_hi'])}]", f"{100 * p['hit_rate']:.0f}"]
        L.append(' & '.join([name] + x + y) + ' \\\\')
pa_only = {(q['group'], q['setting']) for q in rows if q['task'] == 'pa'} - {(q['group'], q['setting']) for q in rows if q['task'] == 'xgb'}
assert not pa_only, pa_only
tex = ('% Held-out-gene evaluation profile, XGBoost and PA. Generated by scripts/paper_build/generators/heldout_profile.py (issue #39).\n'
       '\\begingroup\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n\\begin{adjustbox}{max width=\\textwidth}\n'
       '\\begin{tabular}{l|lllllll|lll}\n\\toprule\n'
       ' & \\multicolumn{7}{c|}{XGBoost} & \\multicolumn{3}{c}{PA} \\\\\n'
       '\\cmidrule(lr){2-8}\\cmidrule(lr){9-11}\n'
       ' & & Expert & \\multicolumn{2}{c}{Blinded labels} & & Hits vs labels & ClinVar & & Blinded labels & \\\\\n'
       'Setting & Score & AUROC (called) & AUROC [CI] & AP & Hits \\% & Recall / prec. & gene-balanced (genes) & Score & AUROC [CI] & Hits \\% \\\\\n'
       + '\n'.join(L) + '\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\endgroup\n')
open(os.path.join(OUT, 'heldout-profile.tex'), 'w').write(tex)
print('wrote', OUT)
