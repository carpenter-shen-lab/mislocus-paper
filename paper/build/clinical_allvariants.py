"""Clinical and predictor agreement on a declared variant cohort for every paper setting (issue #39).

Settings: the #28 main report (17 image settings and the baselines) and the fine-tuned channel grid (#33 SC ft 3ch/2ch ViT, #37
SC ft 3ch/2ch MAE), joined per task. q-values: *_q = BH over all settings of a task and predictor, *_q_main = BH over the #28
report settings only (the family of the reports and of table1.csv); tables with other families recompute BH from the p-values.
Inputs are the stored
clinical-alleles tables of the reports (no score is recomputed). Output (OUT_DIR): pooled.csv and within.csv
(``prot_loc_benchmark.benchmark.clinical_cohort``) for the cohort, rules38-clinvar.csv (the ClinVar column of the submitted vs
revised rule table, #38: within-gene AUROC of the XGBoost score under the submitted and the revised rule, on the cohort's variants;
complete pairs under the submitted rule = variants scored in both batches of a pair) and check.txt.

--check-complete-pairs recomputes the complete-pair cohort and asserts that it reproduces the stored report values (stratified
AUROC and its permutation p, Mann-Whitney p, Fisher p) for every setting.
Usage: python clinical_allvariants.py OUT_DIR [--cohort any_available|complete_pair_any] [--check-complete-pairs]
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from prot_loc_benchmark.benchmark.clinical_cohort import cohort_statistics  # noqa: E402

RUNS = (WORK + 'runs')
SETS = [(RUNS / 'issue-28/reports/main', None),
        (RUNS / 'issue-33/comparison/all-genes', ('subcell_finetuned_rbg_vit_s42', 'subcell_finetuned_bg_vit_s42')),
        (RUNS / 'issue-37/comparison-mae/all-genes', ('subcell_finetuned_rbg_mae_s42', 'subcell_finetuned_bg_mae_s42'))]
PREDICTORS = ['clinvar', 'alphamissense', 'esm1b', 'revel', 'mutpred']


def load(task):
    frames, settings = [], []
    for d, reps in SETS:
        a = pl.read_parquet(d / task / 'clinical-alleles.parquet')
        if reps:
            a = a.filter(pl.col('representation').is_in(list(reps)))
        frames.append(a)
        for k in a.select('representation', 'channel').unique(maintain_order=True).iter_rows():
            if k not in settings:
                settings.append(k)
    return pl.concat(frames), settings


def run(cohort, out):
    sys.path.insert(0, str(ROOT / 'paper/items'))
    import registry as R
    pooled, within = [], []
    for task in ('xgb', 'pa'):
        a, settings = load(task)
        # the paper family (*_q): every setting except registry.EXCLUDED_SETTINGS (DINOv3 ViT-B since 2026-11-18); the
        # *_q_main columns keep the #28 report family (with ViT-B), which is what the stored reports hold (--check-complete-pairs)
        paper = [k for k in settings if not R.excluded(*k)]
        p, w = cohort_statistics(a, task, cohort, paper, PREDICTORS)
        main = set(pl.read_parquet(SETS[0][0] / task / 'clinical-alleles.parquet').select('representation', 'channel').unique().iter_rows())
        p28, w28 = cohort_statistics(a, task, cohort, [k for k in settings if k in main], PREDICTORS)
        key = ['predictor', 'representation', 'channel']
        w = w.join(w28.select(key + [pl.col('stratified_AUROC_perm_q').alias('stratified_AUROC_perm_q_main'),
                                     pl.col('within_TP_perm_q').alias('within_TP_perm_q_main')]), on=key, how='left')
        p = p.join(p28.select(key + [pl.col('MWU_q').alias('MWU_q_main'), pl.col('fisher_q').alias('fisher_q_main')]), on=key, how='left')
        pooled.append(p)
        within.append(w)
    pooled, within = pl.concat(pooled, how='diagonal_relaxed'), pl.concat(within, how='diagonal_relaxed')
    if out:
        out.mkdir(parents=True, exist_ok=True)
        pooled.write_csv(out / 'pooled.csv')
        within.write_csv(out / 'within.csv')
    return pooled, within


def check(pooled, within):
    """The complete-pair recomputation reproduces the stored reports."""
    lines, worst = [], {}
    for d, reps in SETS:
        w = pl.read_csv(d / 'gene-balanced/clinical-within-gene.csv', infer_schema_length=None).filter(
            (pl.col('cohort') == 'ANY_complete_pair') & (pl.col('tier') == 'coarse'))
        if reps:
            w = w.filter(pl.col('representation').is_in(list(reps)))
        m = w.join(within, on=['task', 'predictor', 'representation', 'channel'], suffix='_new')
        for col in ('stratified_AUROC', 'stratified_AUROC_perm_p', 'within_TP_perm_p') + (('stratified_AUROC_perm_q',) if not reps else ()):
            if col.endswith('_q'):
                m = m.with_columns(pl.col('stratified_AUROC_perm_q_main').alias('stratified_AUROC_perm_q_new'))
            x = (m[col].cast(pl.Float64) - m[col + '_new'].cast(pl.Float64)).abs().max()
            worst[(d.name, col)] = x
        for task in ('xgb', 'pa'):
            c = pl.read_csv(d / task / 'continuous-statistics.csv', infer_schema_length=None).filter(pl.col('tier') == 'coarse')
            b = pl.read_csv(d / task / 'binary-statistics.csv', infer_schema_length=None).filter(pl.col('cohort') == 'complete_pair_any')
            if reps:
                c, b = c.filter(pl.col('representation').is_in(list(reps))), b.filter(pl.col('representation').is_in(list(reps)))
            pc = pooled.filter(pl.col('task') == task)
            mc = c.join(pc, on=['predictor', 'representation', 'channel'], suffix='_new')
            mb = b.join(pc, on=['predictor', 'representation', 'channel'], suffix='_new')
            worst[(d.name, task, 'MWU_p rel')] = float(((mc['MWU_p'].cast(pl.Float64) - mc['MWU_p_new']).abs() / mc['MWU_p'].cast(pl.Float64)).max())
            worst[(d.name, task, 'fisher_p rel')] = float(((mb['fisher_p'].cast(pl.Float64) - mb['fisher_p_new']).abs() / mb['fisher_p'].cast(pl.Float64)).max())
            worst[(d.name, task, 'F1')] = float((mb['F1'].cast(pl.Float64) - mb['F1_new']).abs().max())
            if not reps:
                worst[(d.name, task, 'MWU_q rel')] = float(((mc['MWU_q'].cast(pl.Float64) - mc['MWU_q_main']).abs() / mc['MWU_q'].cast(pl.Float64)).max())
                worst[(d.name, task, 'fisher_q rel')] = float(((mb['fisher_q'].cast(pl.Float64) - mb['fisher_q_main']).abs() / mb['fisher_q'].cast(pl.Float64)).max())
    for k, v in worst.items():
        lines.append(f'{k}: max diff {v:.3g}')
        assert v is not None and v < 1e-9, (k, v)
    return lines


def rules38(cohort, settings_csv=RUNS / 'issue-38/submitted-vs-revised.csv'):
    """ClinVar within-gene AUROC (submitted / revised rule) per XGBoost setting, as compare_rules_38.py, for a cohort."""
    from prot_loc_benchmark.benchmark.calibration import BIOREP_PAIRS
    pair_of = {b: p for p, bs in BIOREP_PAIRS.items() for b in bs}
    cl = pl.read_parquet(SETS[0][0] / 'xgb/clinical-alleles.parquet').filter(pl.col('predictor') == 'clinvar').select('allele', 'coarse_label').unique('allele')
    cl = cl.filter(pl.col('coarse_label').is_in(['Pathogenic', 'Benign'])).select('allele', (pl.col('coarse_label') == 'Pathogenic').cast(pl.Int8).alias('path'))

    def within(df):   # = compare_rules_38.within
        d = df.join(cl, on='allele').with_columns(gene=pl.col('allele').str.split('_').list.first())
        c = t = 0.0
        for _, g in d.group_by('gene'):
            y = g['path'].to_numpy(); s_ = g['score'].to_numpy()
            if y.min() == y.max():
                continue
            diff = s_[y == 1][:, None] - s_[y == 0][None, :]
            c += (diff > 0).sum() + .5 * (diff == 0).sum(); t += diff.size
        return c / t if t else np.nan

    sub = pl.read_parquet(RUNS / 'issue-38/submitted-rule-xgb-batch-scores.parquet').rename({'allele_var': 'allele'})
    v2s = pl.read_parquet(SETS[0][0] / 'xgb/allele_summary.parquet')
    rows = []
    for (rep, ch), g in sorted(sub.group_by('representation', 'channel'), key=lambda kv: kv[0]):
        a1 = g.group_by('allele').agg(pl.col('auroc_mean').mean().alias('score'))
        if cohort == 'complete_pair_any':
            x = g.select('allele', 'batch').with_columns(pair=pl.col('batch').replace_strict(pair_of, return_dtype=pl.Utf8))
            keep = x.group_by('allele', 'pair').agg(pl.col('batch').n_unique().alias('nb')).filter(pl.col('nb') == 2)['allele'].unique()
            a1 = a1.filter(pl.col('allele').is_in(keep.to_list()))
        v = v2s.filter((pl.col('representation') == rep) & (pl.col('channel') == ch))
        a2 = v.filter(pl.col('cohort') == 'any_available').select('allele', pl.col('mean_score').alias('score'))
        if cohort == 'complete_pair_any':
            a2 = a2.filter(pl.col('allele').is_in(v.filter(pl.col('cohort') == 'complete_pair_any')['allele'].to_list()))
        rows.append({'representation': rep, 'channel': ch, 'cohort': cohort, 'clinvar_sub': within(a1), 'clinvar_rev': within(a2)})
    return pl.DataFrame(rows)


def check38(cp):
    """Complete pairs reproduce the stored #38 ClinVar column."""
    sys.path.insert(0, str(ROOT / 'paper/items'))
    import registry as R
    name = {s.key: s.name for s in R.ALL_SETTINGS if s.xgb is not None}   # the stored #38 table has every scored setting
    st = pl.read_csv(RUNS / 'issue-38/submitted-vs-revised.csv', infer_schema_length=None).filter(pl.col('task') == 'xgb')
    cp = cp.with_columns(setting=pl.Series([name[k] for k in cp.select('representation', 'channel').iter_rows()]))
    m = st.join(cp, on='setting', suffix='_new')
    assert st.height == cp.height == m.height, (st.height, cp.height, m.height)
    d = float((m['clinvar_sub'].cast(pl.Float64) - m['clinvar_sub_new']).abs().max())
    e = float((m['clinvar_rev'].cast(pl.Float64) - m['clinvar_rev_new']).abs().max())
    assert d < 1e-12 and e < 1e-12, (d, e)
    return [f'#38 ClinVar column, complete pairs vs stored: max diff submitted {d:.3g}, revised {e:.3g}']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--cohort', default='any_available')
    ap.add_argument('--check-complete-pairs', action='store_true')
    a = ap.parse_args()
    lines = []
    if a.check_complete_pairs:
        lines += ['complete_pair_any recomputation vs stored reports:'] + check(*run('complete_pair_any', None))
        lines += check38(rules38('complete_pair_any'))
    p, w = run(a.cohort, a.out)
    sys.path.insert(0, str(ROOT / 'paper/items'))
    import registry as R
    r38 = rules38(a.cohort)
    r38 = r38.filter(~pl.struct('representation', 'channel').map_elements(lambda k: R.excluded(k['representation'], k['channel']), return_dtype=pl.Boolean))
    r38.write_csv(a.out / 'rules38-clinvar.csv')
    wx = w.filter((pl.col('task') == 'xgb') & (pl.col('predictor') == 'clinvar')).select('representation', 'channel', 'stratified_AUROC')
    m38 = r38.join(wx, on=['representation', 'channel'])
    assert m38.height == r38.height and (m38['clinvar_rev'] - m38['stratified_AUROC']).abs().max() < 1e-12   # revised = Table 1 value
    lines.append(f'rules38-clinvar.csv: {r38.height} XGBoost settings, revised column equals within.csv')
    lines.append(f'{a.cohort}: {p.height} pooled rows, {w.height} within rows; ClinVar labelled '
                 + ', '.join(f"{t} {p.filter((pl.col('task') == t) & (pl.col('predictor') == 'clinvar'))['n_labelled'][0]}" for t in ('xgb', 'pa')))
    (a.out / 'check.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
