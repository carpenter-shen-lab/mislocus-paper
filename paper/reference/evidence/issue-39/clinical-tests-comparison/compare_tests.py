"""Comparison of clinical-agreement tests (#39, comparison only; no paper change).
All available variants (any_available cohort), coarse P/B labels, stored per-variant scores (clinical-alleles.parquet of
#28 main, #33 all-genes, #37 MAE all-genes). For each setting x task x predictor:
 1. within-gene (pair-pooled) AUROC + gene-bootstrap 95% CI: genes with both classes resampled with replacement,
    2000 draws, seed 0, one draw matrix shared by all settings of a task/predictor (paired);
 2. pooled Mann-Whitney AUROC (U / nP nB), two-sided p, BH across settings;
 3. current within-gene permutation p and BH q (2000 within-gene permutations, seed 0; from part1 recomputation).
Usage: python compare_tests.py <out_dir>
"""
import os, sys
import numpy as np, polars as pl
from scipy.stats import mannwhitneyu

R = '/analysis/mislocus/runs/'
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
SRC = [R + 'issue-28/reports/main/', R + 'issue-33/comparison/all-genes/', R + 'issue-37/comparison-mae/all-genes/']
NAMES = {('subcell_finetuned_vit', 'EMBED'): 'SC ft/ViT', ('subcell_finetuned_mae', 'EMBED'): 'SC ft/MAE',
         ('subcell_finetuned_rbg_vit_s42', 'EMBED'): 'SC ft 3ch/ViT', ('subcell_finetuned_bg_vit_s42', 'EMBED'): 'SC ft 2ch/ViT',
         ('subcell_finetuned_rbg_mae_s42', 'EMBED'): 'SC ft 3ch/MAE', ('subcell_finetuned_bg_mae_s42', 'EMBED'): 'SC ft 2ch/MAE',
         ('cytoself', 'combined'): 'Cytoself',
         ('subcell_frozen_rybg_vit', 'EMBED'): 'SC frozen 4ch/ViT', ('subcell_frozen_rybg_mae', 'EMBED'): 'SC frozen 4ch/MAE',
         ('subcell_portable_rbg_mae', 'EMBED'): 'SC frozen 3ch/MAE', ('subcell_portable_rbg_vit', 'EMBED'): 'SC frozen 3ch/ViT',
         ('subcell_frozen_bg_vit', 'EMBED'): 'SC frozen 2ch/ViT', ('subcell_frozen_bg_mae', 'EMBED'): 'SC frozen 2ch/MAE',
         ('vit', 'ALL'): 'MorphEM ALL', ('vit', 'GFP'): 'MorphEM GFP',
         ('dino_vits16', 'ALL'): 'DINOv3 ViT-S ALL', ('dino_vits16', 'GFP'): 'DINOv3 ViT-S GFP',
         ('dino_vitb16', 'ALL'): 'DINOv3 ViT-B ALL', ('dino_vitb16', 'GFP'): 'DINOv3 ViT-B GFP',
         ('cellprofiler', 'ALL'): 'CellProfiler ALL', ('cellprofiler', 'GFP'): 'CellProfiler GFP',
         ('intensity_only', 'GFP'): 'Intensity GFP', ('intensity_only', 'ALL'): 'Intensity ALL',
         ('intensity_only', 'Morph'): 'Intensity context', ('cell_count', 'SITE'): 'Cell count (site)',
         ('cell_count_abundance', 'WELL'): 'Cell count (well)'}
BASE = {'Intensity GFP', 'Intensity ALL', 'Intensity context', 'Cell count (site)', 'Cell count (well)'}
PRED = ['clinvar', 'alphamissense', 'esm1b', 'revel', 'mutpred']
N_BOOT = 2000


def bh(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); q = np.empty(n); run = 1.0
    for k in range(n - 1, -1, -1):
        run = min(run, p[o[k]] * n / (k + 1)); q[o[k]] = run
    return q


def gene_terms(y, s, g):
    """Per gene: concordant P>B pair count (ties 1/2) and nP*nB, for genes with both classes."""
    num, den = {}, {}
    for gene in np.unique(g):
        m = g == gene
        P, B = s[m & (y == 1)], s[m & (y == 0)]
        if len(P) and len(B):
            d = P[:, None] - B[None, :]
            num[gene] = (d > 0).sum() + 0.5 * (d == 0).sum()
            den[gene] = len(P) * len(B)
    return num, den


# collect per-variant rows (prefer #28 for settings it has)
frames, seen = [], set()
for base in SRC:
    for task in ('xgb', 'pa'):
        f = base + f'{task}/clinical-alleles.parquet'
        if not os.path.exists(f):
            continue
        c = pl.read_parquet(f).filter((pl.col('cohort') == 'any_available') & pl.col('predictor').is_in(PRED)
                                      & pl.col('coarse_label').is_in(['Pathogenic', 'Benign']) & pl.col('mean_score').is_not_null())
        c = c.with_columns(setting=pl.struct('representation', 'channel').map_elements(lambda r: NAMES.get((r['representation'], r['channel'])), return_dtype=pl.Utf8),
                           task=pl.lit(task)).drop_nulls('setting')
        c = c.filter(~pl.struct('task', 'setting').is_in(pl.DataFrame([{'task': t, 'setting': s} for t, s in seen], schema={'task': pl.Utf8, 'setting': pl.Utf8}).to_struct()) if seen else pl.lit(True))
        seen |= set(c.select('task', 'setting').unique().iter_rows())
        frames.append(c.select('task', 'setting', 'predictor', 'allele', 'coarse_label', 'mean_score'))
d = pl.concat(frames).with_columns(gene=pl.col('allele').str.split('_').list.first(), y=(pl.col('coarse_label') == 'Pathogenic').cast(pl.Int8))
d = d.filter(~((pl.col('task') == 'pa') & (pl.col('setting') == 'Intensity GFP')))  # n/m in the paper

perm = pl.read_csv(R + 'issue-39/allvariants-part1/out/within-gene-cohorts.csv').filter(pl.col('cohort') == 'any_available') \
    .select('task', 'setting', 'predictor', pl.col('p').alias('perm_p'))
rows = []
for (task, pred), g in d.group_by('task', 'predictor'):
    genes = sorted({x for x in g['gene'].unique().to_list()})
    terms = {}
    for (s,), h in g.group_by('setting'):
        terms[s] = gene_terms(h['y'].to_numpy(), h['mean_score'].to_numpy().astype(float), np.array(h['gene'].to_list()))
    inf_genes = sorted(set().union(*[set(t[0]) for t in terms.values()]))
    rng = np.random.default_rng(0)
    W = rng.multinomial(len(inf_genes), np.full(len(inf_genes), 1 / len(inf_genes)), size=N_BOOT)  # gene counts per draw, shared
    for (s,), h in g.group_by('setting'):
        num, den = terms[s]
        nv = np.array([num.get(x, 0.0) for x in inf_genes]); dv = np.array([den.get(x, 0.0) for x in inf_genes])
        auc = nv.sum() / dv.sum()
        with np.errstate(invalid='ignore'):
            boot = (W @ nv) / (W @ dv)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        y = h['y'].to_numpy(); x = h['mean_score'].to_numpy().astype(float)
        P, B = x[y == 1], x[y == 0]
        r = mannwhitneyu(P, B, alternative='two-sided')
        rows.append(dict(task=task, setting=s, predictor=pred, n_P=len(P), n_B=len(B), n_inf_genes=int((dv > 0).sum()),
                         wg_auc=auc, wg_lo=lo, wg_hi=hi, wg_ci_excl_05=bool(lo > 0.5 or hi < 0.5),
                         pooled_auc=float(r.statistic) / (len(P) * len(B)), mwu_p=float(r.pvalue)))
t = pl.DataFrame(rows).join(perm, on=['task', 'setting', 'predictor'], how='left')
out = []
for (task, pred), g in t.group_by('task', 'predictor'):
    out.append(g.with_columns(mwu_q=pl.Series(bh(g['mwu_p'].to_list())), perm_q=pl.Series(bh(g['perm_p'].fill_null(1).to_list()))))
t = pl.concat(out).with_columns(gap_pooled_minus_wg=pl.col('pooled_auc') - pl.col('wg_auc'), baseline=pl.col('setting').is_in(list(BASE))) \
    .sort('task', 'predictor', 'baseline', 'setting')
t.write_csv(os.path.join(OUT, 'clinical-tests.csv'))

L = []
p = lambda s='': L.append(s)
p('# Clinical-agreement tests compared (all available variants; comparison only)')
p('within-gene AUROC [gene-bootstrap 95% CI, 2000 draws over the genes with both classes, seed 0, shared] | pooled MWU AUROC (p_BH) | within-gene permutation p_BH (current paper)')
for task in ('xgb', 'pa'):
    x = t.filter((pl.col('task') == task) & (pl.col('predictor') == 'clinvar'))
    p(f'\n## ClinVar, {task.upper()}  (n P/B {x["n_P"][0]}/{x["n_B"][0]}, {x["n_inf_genes"][0]} informative genes)')
    p('| Setting | within-gene [CI] | CI excl. 0.5 | perm p_BH | pooled AUROC | MWU p_BH | pooled − within |')
    p('|---|---|---|---|---|---|---|')
    for r in x.iter_rows(named=True):
        p(f"| {r['setting']} | {r['wg_auc']:.3f} [{r['wg_lo']:.3f}, {r['wg_hi']:.3f}] | {'yes' if r['wg_ci_excl_05'] else 'no'} | {r['perm_q']:.4f} | {r['pooled_auc']:.3f} | {r['mwu_q']:.2g} | {r['gap_pooled_minus_wg']:+.3f} |")
    dis = x.filter(pl.col('wg_ci_excl_05') != (pl.col('perm_q') < 0.05))
    p(f"\nDisagreements CI vs permutation: {', '.join(dis['setting'].to_list()) or 'none'}")
    dis2 = x.filter((pl.col('mwu_q') < 0.05) != (pl.col('perm_q') < 0.05))
    p(f"Disagreements pooled MWU vs permutation: {', '.join(dis2['setting'].to_list()) or 'none'}")
    img = x.filter(~pl.col('baseline'))
    p(f"Gap pooled − within, image settings: {img['gap_pooled_minus_wg'].min():+.3f} to {img['gap_pooled_minus_wg'].max():+.3f} (mean {img['gap_pooled_minus_wg'].mean():+.3f}); baselines {x.filter(pl.col('baseline'))['gap_pooled_minus_wg'].min():+.3f} to {x.filter(pl.col('baseline'))['gap_pooled_minus_wg'].max():+.3f}")
p('\n## Four sequence predictors (counts of significant settings; image settings)')
for task in ('xgb', 'pa'):
    for pred in PRED[1:]:
        x = t.filter((pl.col('task') == task) & (pl.col('predictor') == pred) & ~pl.col('baseline'))
        p(f"- {task} {pred}: CI excl 0.5 {int(x['wg_ci_excl_05'].sum())}/{x.height}, perm q<0.05 {int((x['perm_q'] < 0.05).sum())}, MWU q<0.05 {int((x['mwu_q'] < 0.05).sum())}; "
          f"disagree CI vs perm: {', '.join(x.filter(pl.col('wg_ci_excl_05') != (pl.col('perm_q') < 0.05))['setting'].to_list()) or 'none'}; gap {x['gap_pooled_minus_wg'].min():+.3f} to {x['gap_pooled_minus_wg'].max():+.3f}")
open(os.path.join(OUT, 'summary-raw.md'), 'w').write('\n'.join(L) + '\n')
print('\n'.join(L))
