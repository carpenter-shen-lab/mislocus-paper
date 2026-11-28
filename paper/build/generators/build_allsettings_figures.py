"""Appendix Fig. 6 (correlation heatmaps) and Fig. 7 (ClinVar violins) over all settings, including the fine-tuned channel
grid (#33 SC ft 3ch/2ch ViT, #37 SC ft 3ch/2ch MAE, after SC ft/MAE). Issue #39.

Same code path as scripts/rebuttal_l/build_paper_items.py (Builder.correlation, Builder.clinical) and paper_figures.py, with:
  * the four fine-tuned channel-grid settings added in the SC ft group (scores from the #33/#37 all-genes reports, which use the
    same pipeline; check: their copies of SC ft/ViT and SC ft/MAE reproduce the #28 values);
  * "Morphology-only" shown as "Intensity context" (row label) and "context" (tick label), as in the tables;
  * the XGB axis label "AUROC (test plate)";
  * Fig. 7 stars (BH Mann-Whitney) and daggers (BH within-gene permutation) recomputed over the enlarged family: BH over all
    settings of the task (clinvar, coarse labels, complete pairs), as the #28 reports do (check: the #28 rows alone reproduce
    the stored MWU_q and stratified_AUROC_perm_q).
Usage: python build_allsettings_figures.py OUT_DIR   (writes correlation-{xgb,pa} and clinical-{xgb,pa} .pdf/.png/.svg/-data.csv)
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import dataclasses
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / 'paper/items'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import paper_figures as F  # noqa: E402
import registry as R  # noqa: E402

RUNS = (WORK + 'runs')
MAIN = RUNS / 'issue-28/reports/main'
NEW = [('subcell_finetuned_rbg_vit_s42', 'SC ft 3ch/ViT', RUNS / 'issue-33/comparison/all-genes'),
       ('subcell_finetuned_bg_vit_s42', 'SC ft 2ch/ViT', RUNS / 'issue-33/comparison/all-genes'),
       ('subcell_finetuned_rbg_mae_s42', 'SC ft 3ch/MAE', RUNS / 'issue-37/comparison-mae/all-genes'),
       ('subcell_finetuned_bg_mae_s42', 'SC ft 2ch/MAE', RUNS / 'issue-37/comparison-mae/all-genes')]
CHECK = {'issue-33': 'subcell_finetuned_vit', 'issue-37': 'subcell_finetuned_mae'}   # released 4ch copy in each new report set
for rep, name, _ in NEW:
    F.FAMILY[rep] = ('SC ft', F._DEEP['subcell_finetuned_vit'], name.split()[2])
_tick = F.tick_label
F.tick_label = lambda s: 'context' if s.channel == 'Morph' else _tick(s)


def settings_for(task, clinical):
    out = []
    for s in R.task_settings(task):
        if (task == 'pa' and s.key in R.DEGENERATE_PA) or (clinical and s.representation == 'cell_count_abundance'):
            continue
        out.append(dataclasses.replace(s, name='Intensity context') if s.name == 'Morphology-only' else s)
        if s.name == 'SC ft/MAE':
            out += [R.Setting(rep, 'EMBED', name, 'adapted') for rep, name, _ in NEW]
    return out


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p, kind='stable')
    q = np.empty(n)
    m = 1.0
    for k in range(n - 1, -1, -1):
        i = order[k]
        m = min(m, p[i] * n / (k + 1))
        q[i] = m
    return q


def read(sub, name, new_only=True):
    """#28 frame plus the new representations from the #33/#37 report sets (and their released-4ch copies for the checks)."""
    frames = [pd.read_csv(MAIN / sub / name) if name.endswith('.csv') else pd.read_parquet(MAIN / sub / name)]
    for rep, _, src in NEW:
        f = pd.read_csv(src / sub / name) if name.endswith('.csv') else pd.read_parquet(src / sub / name)
        frames.append(f[f.representation == rep])
    return pd.concat(frames, ignore_index=True)


def check_copy(sub, name, cols, filt):
    """The #33/#37 copies of the released 4ch settings reproduce the #28 values used for the existing rows."""
    a = pd.read_csv(MAIN / sub / name) if name.endswith('.csv') else pd.read_parquet(MAIN / sub / name)
    for tag, rep in CHECK.items():
        src = next(s for _, _, s in NEW if tag in str(s))
        b = pd.read_csv(src / sub / name) if name.endswith('.csv') else pd.read_parquet(src / sub / name)
        x, y = filt(a[a.representation == rep]), filt(b[b.representation == rep])
        m = x.merge(y, on=[c for c in x.columns if c not in cols], suffixes=('', '_new'))
        assert len(m) == len(x) == len(y) and all(np.allclose(m[c], m[c + '_new'], equal_nan=True) for c in cols), (tag, sub, name)


def correlation(out):
    for task in ['xgb', 'pa']:
        settings = settings_for(task, clinical=False)
        summary = read(task, 'allele_summary.parquet')
        summary = summary[summary.cohort == 'any_available']
        check_copy(task, 'allele_summary.parquet', ['mean_score'], lambda f: f[f.cohort == 'any_available'][['allele', 'mean_score']])
        groups = [summary[(summary.representation == s.representation) & (summary.channel == s.channel)].set_index('allele').mean_score
                  for s in settings]
        alleles = sorted(groups[0].index)
        assert all(set(g.index) == set(alleles) for g in groups)
        a = np.array([[g[v] for v in alleles] for g in groups])
        matrix = np.corrcoef(a)
        rows = [{'left': settings[i].name, 'right': settings[j].name, 'n_alleles': len(alleles), 'Pearson_r': matrix[i, j]}
                for i in range(len(settings)) for j in range(len(settings))]
        pd.DataFrame(rows).to_csv(out / f'correlation-{task}-data.csv', index=False)
        F.save(F.correlation(matrix, settings), out, f'correlation-{task}')
        print('correlation', task, len(settings), 'settings', len(alleles), 'alleles')


COHORT = os.environ.get('MISLOCUS_CLINICAL_COHORT', 'any_available')   # all available variants (complete_pair_any: earlier analysis)
ALLV = RUNS / 'issue-39/clinical-allvariants'   # scripts/paper_build/clinical_allvariants.py (BH over all settings of a task)
ALIGN = RUNS / 'issue-39/clinical-align/clinvar-wg.csv'   # scripts/paper_build/clinvar_wg.py (Table 2 convention)


def clinical(out):
    for task in ['xgb', 'pa']:
        settings = settings_for(task, clinical=True)
        alleles = read(task, 'clinical-alleles.parquet')
        sel = alleles[(alleles.cohort == COHORT) & (alleles.predictor == 'clinvar') & alleles.coarse_label.isin(['Pathogenic', 'Benign'])]
        rows = sel.rename(columns={'mean_score': 'score', 'coarse_label': 'label'})[['representation', 'channel', 'allele', 'label', 'score']]
        check_copy(task, 'clinical-alleles.parquet', ['mean_score'],
                   lambda f: f[(f.cohort == COHORT) & (f.predictor == 'clinvar')][['allele', 'coarse_label', 'mean_score']])
        stats = read(task, 'continuous-statistics.csv')
        stats = stats[(stats.predictor == 'clinvar') & (stats.tier == 'coarse')].copy()
        within = read('gene-balanced', 'clinical-within-gene.csv')
        within = within[(within.task == task) & (within.predictor == 'clinvar') & (within.tier == 'coarse') & (within.cohort == 'ANY_complete_pair')].copy()
        # BH over the enlarged family; the #28 rows alone must reproduce the stored q-values
        old = ~stats.representation.isin([r for r, _, _ in NEW])
        assert np.allclose(bh(stats.loc[old, 'MWU_p']), stats.loc[old, 'MWU_q']), ('MWU family', task)
        stats['MWU_q_28'] = stats['MWU_q']
        stats['MWU_q'] = bh(stats['MWU_p'])
        wold = ~within.representation.isin([r for r, _, _ in NEW])
        ok = within['stratified_AUROC_perm_p'].notna()
        assert np.allclose(bh(within.loc[wold & ok, 'stratified_AUROC_perm_p']), within.loc[wold & ok, 'stratified_AUROC_perm_q']), ('within family', task)
        within['within_q_28'] = within['stratified_AUROC_perm_q']
        within.loc[ok, 'stratified_AUROC_perm_q'] = bh(within.loc[ok, 'stratified_AUROC_perm_p'])
        stats = stats.merge(within[['representation', 'channel', 'stratified_AUROC', 'stratified_AUROC_perm_p', 'stratified_AUROC_perm_q', 'within_q_28']]
                            .rename(columns={'stratified_AUROC_perm_q': 'within_q'}), on=['representation', 'channel'], how='left')
        if COHORT == 'any_available':
            # all available variants: Mann-Whitney and within-gene tests of the recomputation; the complete-pair values above
            # (BH over the same enlarged family) are kept as MWU_q_28 / within_q_28 to report which marks change
            old = stats[['representation', 'channel', 'MWU_q', 'within_q']].rename(columns={'MWU_q': 'MWU_q_28', 'within_q': 'within_q_28'})
            pc = pd.read_csv(ALLV / 'pooled.csv')
            pc = pc[(pc.task == task) & (pc.predictor == 'clinvar')][['representation', 'channel', 'n_pathogenic', 'n_benign', 'MWU_p', 'MWU_q']]
            wc = pd.read_csv(ALLV / 'within.csv')
            wc = wc[(wc.task == task) & (wc.predictor == 'clinvar')][['representation', 'channel', 'stratified_AUROC', 'stratified_AUROC_perm_p', 'stratified_AUROC_perm_q']]
            stats = pc.merge(wc.rename(columns={'stratified_AUROC_perm_q': 'within_q'}), on=['representation', 'channel']).merge(old, on=['representation', 'channel'], how='left')
            stats = stats[[k in set(zip(old.representation, old.channel)) for k in zip(stats.representation, stats.channel)]].copy()
            stats['MWU_q'] = bh(stats['MWU_p'])          # the same family as the complete-pair marks
            # daggers: BH over all scored settings of Tables 2 and 4 (26 XGB, 23 PA; clinical-align 2026-11-17, clinvar_wg.py),
            # not only the settings drawn in the figure; no dagger changes against the figure family (checked 2026-11-17)
            al = pd.read_csv(ALIGN)
            al = al[(al.family == 'main') & (al.predictor == 'clinvar') & (al.cohort == COHORT) & (al.task == task)]
            qa = {(r.representation, r.channel): (r.q_w, r.p2_w) for r in al.itertuples()}
            # PA Intensity GFP (n/m) is outside the family and is not drawn in the PA figure
            assert all(abs(qa[k][1] - p) < 1e-12 for k, p in zip(zip(stats.representation, stats.channel), stats['stratified_AUROC_perm_p']) if k in qa), task
            stats['within_q'] = [qa[k][0] if k in qa else np.nan for k in zip(stats.representation, stats.channel)]
            assert {s.key for s in settings} <= set(qa), ('figure setting outside the BH family', task)
        keys = {s.key for s in settings}
        rows = rows[[k in keys for k in zip(rows.representation, rows.channel)]]
        fig = F.clinical(rows, settings, stats, task)
        if task == 'xgb':
            fig.axes[0].set_ylabel('AUROC (test plate)')
        else:
            fig.axes[0].set_ylabel('mAP norm (test plate)')
        data = rows.merge(stats[['representation', 'channel', 'n_pathogenic', 'n_benign', 'MWU_p', 'MWU_q', 'stratified_AUROC', 'within_q']],
                          on=['representation', 'channel'])
        data.to_csv(out / f'clinical-{task}-data.csv', index=False)
        F.save(fig, out, f'clinical-{task}', tight=False)
        st = stats[[k in keys for k in zip(stats.representation, stats.channel)]]
        for _, r in st.iterrows():
            for new, old_, what in ((r['MWU_q'], r['MWU_q_28'], 'MWU star'), (r['within_q'], r['within_q_28'], 'within dagger')):
                if pd.notna(old_) and F.style.stars(new) != F.style.stars(old_):
                    print('STAR CHANGE', task, r['representation'], r['channel'], what, F.style.stars(old_), '->', F.style.stars(new),
                          f'(q {old_:.3g} -> {new:.3g})')
        print('clinical', task, len(settings), 'settings')


if __name__ == '__main__':
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    correlation(out)
    clinical(out)
