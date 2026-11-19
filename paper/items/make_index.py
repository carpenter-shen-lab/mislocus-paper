#!/usr/bin/env python3
"""Issue #28: before/after index (index.md) of every regenerated paper item.

"Before" values come from the release candidate (frozen-results, figure data CSVs) and from the
#18 comparison rows ``v1-lenient``, which reproduce the paper's Table 1 exactly; "after" values come
from the tables/figure CSVs written by build_paper_items.py.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import registry as R  # noqa: E402

RC = (RC + '')
I18 = R.RUNS / 'issue-18/reports/v2-001/comparison'


def pct(x):
    return '–' if pd.isna(x) else f'{100 * x:.1f}'


def num(x, d=3):
    return '–' if pd.isna(x) else f'{x:.{d}f}'


def md_table(frame: pd.DataFrame) -> str:
    cols = list(frame.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(str(v) for v in row) + ' |' for row in frame.itertuples(index=False)]
    return '\n'.join(lines)


def shap_lines(items: Path) -> list[str]:
    lines = []
    for ch in ['GFP', 'ALL']:
        old = pd.read_csv(RC / 'figures' / f'shap-{ch}-data.csv')
        new = pd.read_csv(items / 'figures' / f'shap-{ch}-data.csv')
        lines.append(f"- {ch}: top-3 before {', '.join(old.feature.head(3))}; after {', '.join(new.feature.head(3))}.")
    lines.append('- Changed: recomputed on the v2 control population (controls filtered like variants), same design (Batch 13, T4, '
                 'CPU AUROC >= 0.90, classifier bootstrap 10,000, seed 42); classifier counts in the caption/receipt.')
    return lines


def track3_table(tab: Path) -> str:
    t = pd.read_csv(tab / 'supp-track3.csv')
    wide = t.pivot_table(index='setting', columns='condition', values='xgb_hit_rate', sort=False)
    wide = (100 * wide).round(1).reset_index()
    return md_table(wide.fillna('–'))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--build-result', type=Path)
    a = ap.parse_args()
    tab = a.items / 'tables'
    t1 = pd.read_csv(tab / 'table1.csv')
    hits = pd.read_csv(I18 / 'hit-rates.csv')
    clin = pd.read_csv(I18 / 'clinvar.csv')
    labs = pd.read_csv(I18 / 'author-labels.csv')
    out = ['# Issue #28: before/after index of the regenerated paper items', '',
           'Before = release candidate 2026-10-27 (protocol v1, lenient any-batch rule). After = protocol T4 v2 '
           '(Šidák any-batch rule, XGB eligibility, controls filtered like variants). Hit rates in %. Paths are relative to '
           '`runs/issue-28/paper-v2/`; the figures-only manuscript is `runs/issue-28/manuscript-v2/manuscript/build/main.pdf`.', '']
    if a.build_result and a.build_result.is_file():
        out += [f"Manuscript build: `{json.loads(a.build_result.read_text())['status']}`.", '']

    # ---------------- Table 1
    rows = []
    for _, r in t1.iterrows():
        key = (r.representation, r.channel)
        old = {}
        if key in R.PAPER_ORDER:
            for task in ['xgb', 'pa']:
                k = (hits.task == task) & (hits.representation == key[0]) & (hits.channel == key[1])
                old[task] = hits[k & (hits.condition == 'v1-lenient') & (hits.cohort == 'any_available')].hit_rate.iloc[0]
                c = (clin.task == task) & (clin.representation == key[0]) & (clin.channel == key[1])
                old[task + 'F1'] = clin[c & (clin.condition == 'v1-lenient') & (clin.cohort == 'complete_pair_any')].F1.iloc[0]
        rows.append({'Setting': r.setting, 'Group': r.group,
                     'XGB hits old': pct(old.get('xgb')), 'XGB hits new (gene-macro [CI])':
                         f"{pct(r.xgb_hit_rate)} ({pct(r.xgb_hit_rate_gene_macro)} [{pct(r.xgb_hit_rate_gene_macro_lo)}–{pct(r.xgb_hit_rate_gene_macro_hi)}])",
                     'XGB ctrl': pct(r.xgb_control_hit_rate),
                     'PA hits old': pct(old.get('pa')),
                     'PA hits new': pct(r.pa_hit_rate) if r.pa_available else '–',
                     'XGB F1 old→new': f"{num(old.get('xgbF1'))} → {num(r.xgb_clinvar_F1)}",
                     'PA F1 old→new': f"{num(old.get('paF1'))} → {num(r.pa_clinvar_F1)}" if r.pa_available else '–',
                     'L0 XGB / PA': f"{int(r.xgb_L0_pos_called)}/9 / " + (f"{int(r.pa_L0_pos_called)}/9" if r.pa_available else '–')})
    out += ['## Table 1 (main): hit rates + ClinVar → Table 1a (detection, controls, scores, Lacoste L0) and 1b (ClinVar)', '',
            '- Files: `tables/table1a.tex`, `tables/table1b.tex`, `tables/table1.csv` (all columns). Split in two for page width.',
            '- Changed: Šidák rule instead of lenient any-batch; 22 XGB / 19 PA settings in frozen / adapted / baseline groups; gene-macro '
            'hit rates with gene-bootstrap CIs; control hit rate; within-gene ClinVar test; Lacoste L0. The paper\'s "Null p95" column '
            'is dropped (thresholds now depend on the number of batches; see the controls figure). XGB any-available cohort 931 → 980 '
            'alleles (v2 fold rule); ClinVar statistics on complete pairs 680 → 892 (XGB), 912 (PA). BH families span all settings of '
            'the table, so p_BH of the nine paper settings also changes because the family grew.', '', md_table(pd.DataFrame(rows)), '']

    # ---------------- Fig. 3
    old_c = pd.read_csv(RC / 'frozen-results/clinical/continuous-statistics.csv')
    old_c = old_c[(old_c.predictor == 'clinvar') & (old_c.comparison == 'Pathogenic_vs_Benign')]
    new_x = pd.read_csv(a.items / 'figures/clinical-xgb-data.csv').drop_duplicates(['representation', 'channel'])
    new_p = pd.read_csv(a.items / 'figures/clinical-pa-data.csv').drop_duplicates(['representation', 'channel'])
    out += ['## Fig. 3: ClinVar score violins (`figures/clinical-xgb.*`, `figures/clinical-pa.*`)', '',
            f"- Before: 9 settings each; BH Mann-Whitney q<0.05 in {int((old_c[old_c.task == 'xgb'].MWU_q < .05).sum())}/9 XGB and "
            f"{int((old_c[old_c.task == 'pa'].MWU_q < .05).sum())}/9 PA settings.",
            f"- After: {len(new_x)} XGB / {len(new_p)} PA settings (v2 scores, complete pairs); BH MWU q<0.05 in "
            f"{int((new_x.MWU_q < .05).sum())}/{len(new_x)} XGB and {int((new_p.MWU_q < .05).sum())}/{len(new_p)} PA; within-gene BH "
            f"q<0.05 (daggers) in {int((new_x.within_q < .05).sum())}/{len(new_x)} XGB and {int((new_p.within_q < .05).sum())}/{len(new_p)} PA.",
            '- The well-level cell-count baseline is omitted from the violins (its score is |log2 abundance ratio|, not an AUROC); it is in Table 1.', '']

    # ---------------- Table 2
    old_b = pd.read_csv(RC / 'frozen-results/clinical/binary-statistics.csv')
    old_b = old_b[(old_b.predictor != 'clinvar') & (old_b.rule == 'any')]
    new_b = pd.read_csv(tab / 'table2.csv')
    orig = new_b[[(r, c) in R.PAPER_ORDER for r, c in zip(new_b.representation, new_b.channel)]]
    out += ['## Table 2: sequence-predictor agreement (`tables/table2-xgb.tex`, `tables/table2-pa.tex`, `tables/table2.csv`)', '',
            f"- Before: Fisher p_BH<0.05 in {int((old_b[old_b.task == 'xgb'].fisher_q < .05).sum())}/36 XGB and "
            f"{int((old_b[old_b.task == 'pa'].fisher_q < .05).sum())}/36 PA (setting, predictor) cells.",
            f"- After (nine paper settings): {int((orig[orig.task == 'xgb'].fisher_q < .05).sum())}/36 XGB and "
            f"{int((orig[orig.task == 'pa'].fisher_q < .05).sum())}/36 PA; within-gene BH q<0.05 in "
            f"{int((orig[orig.task == 'xgb'].within_q < .05).sum())}/36 XGB and {int((orig[orig.task == 'pa'].within_q < .05).sum())}/36 PA. "
            f"All settings: {len(new_b[new_b.task == 'xgb']) // 4} XGB, {len(new_b[new_b.task == 'pa']) // 4} PA.",
            '- Changed: v2 hits; within-gene permutation p (BH) column added; split into XGB and PA blocks.', '']

    # ---------------- Fig. 4 + HPA table
    hpa = pd.read_csv(tab / 'supp-hpa.csv')
    old_h = pd.read_csv(RC / 'frozen-results/hpa/summary.csv')
    same = all(abs(hpa.set_index(['representation', 'channel']).loc[(r.representation, r.channel), 'mean_display'] - r.mean_norm) < 1e-9
               for r in old_h.itertuples())
    out += ['## Fig. 4 and HPA numbers table (`figures/hpa.*`, `tables/supp-hpa.tex`)', '',
            f"- HPA is protocol-independent: the nine paper settings are unchanged ({'identical to the release candidate' if same else 'MISMATCH'}).",
            '- Added: frozen SubCell 4ch/2ch, DINOv3 ViT-S/B, intensity baselines; gene-bootstrap 95% CI panel (#7 method); sperm-tail '
            'locations flagged (†) and an 18-location sensitivity column.', '',
            md_table(pd.DataFrame({'Setting': hpa.setting, 'Mean [CI]': [f'{m:.3f} [{l:.3f}, {h:.3f}]' for m, l, h in zip(hpa.mean_display, hpa.ci_lo, hpa.ci_hi)],
                                   'Significant /21': hpa.significant, 'No sperm tail: mean, sig.': [f'{m:.3f}, {s}/{n}' for m, s, n in
                                                                                                    zip(hpa.mean_no_sperm, hpa.significant_no_sperm, hpa.locations_no_sperm)]})), '']

    # ---------------- Supplement
    strict = pd.read_csv(tab / 'supp-strict.csv')
    srows = []
    for r in strict.itertuples():
        key = (r.representation, r.channel)
        old = {}
        if key in R.PAPER_ORDER:
            for task in ['xgb', 'pa']:
                k = (hits.task == task) & (hits.representation == key[0]) & (hits.channel == key[1])
                old[task] = hits[k & (hits.condition == 'v1-lenient') & (hits.cohort == 'complete_pair_any')].hit_rate.iloc[0]
                old[task + 's'] = hits[k & (hits.condition == 'v1-strict')].hit_rate.iloc[0]
        srows.append({'Setting': r.setting, 'XGB strict old→new': f"{pct(old.get('xgbs'))} → {pct(r.xgb_hit_rate)}",
                      'PA strict old→new': f"{pct(old.get('pas'))} → {pct(r.pa_hit_rate)}" if r.pa_available else '–'})
    out += ['## Supplement: strict all-batches table (`tables/supp-strict.tex`)', '',
            '- Changed: v2 XGB; complete-pair cohort 680 → 892 XGB alleles; gene-macro CIs and control rates added.', '',
            md_table(pd.DataFrame(srows)), '']
    old_ctrl = {}
    for name in ['controls-xgb-cellprofiler', 'controls-xgb-subcell_portable_rbg_mae', 'controls-pa-cellprofiler', 'controls-pa-subcell_portable_rbg_mae']:
        o = pd.read_csv(RC / 'figures' / f'{name}-data.csv').groupby('channel').control_p95.first()
        n = pd.read_csv(a.items / 'figures' / f'{name}-data.csv').groupby('channel')[['control_p95', 'sidak_k2']].first()
        old_ctrl[name] = '; '.join(f"{ch}: p95 {o[ch]:.3f} → {n.loc[ch, 'control_p95']:.3f} (Šidák k=2 {n.loc[ch, 'sidak_k2']:.3f})" for ch in n.index)
    out += ['## Supplement: control score distributions (`figures/controls-*`)', '',
            *[f'- `{k}`: {v}' for k, v in old_ctrl.items()],
            '- Changed: XGB controls are the v2 calibration population (filtered like variants); Šidák k=2 line added. PA unchanged.', '',
            '## Supplement: SHAP control-model figure (`figures/shap-GFP.*`, `figures/shap-ALL.*`)', '',
            *shap_lines(a.items), '',
            '## Supplement: top-K figure → `figures/topk-nested.*` (#7)', '',
            '- Replaced the circular curve (ranking used the evaluated data; peak ClinVar F1 0.600 GFP / 0.481 ALL) by the nested '
            'version: training-fold importance ranking vs 20 random K-subsets, PA gene-macro mAP and Šidák hit rate.', '',
            '## Supplement: correlation heatmaps (`figures/correlation-*`)', '',
            '- Before: 9 settings, 931 XGB / 993 PA alleles. After: all settings (22 XGB, 19 PA), v2 any-available cohort (980 / 993).', '',
            '## Supplement: predictor table, strict rule (`tables/supp-predictors-strict-*.tex`)', '',
            '- v2 strict-rule hits for all settings, with within-gene BH column.', '',
            '## New supplementary items (rebuttal appendix)', '',
            '- `tables/supp-v1-v2.tex`: v1 vs v2 sensitivity for the nine paper settings (#18).',
            '- `tables/supp-gene-balanced.tex`: gene-macro vs pooled hit rates and scores, with rank changes (#8).',
            '- `tables/supp-lacoste.tex`: Lacoste L0_author agreement (#5).',
            '- `tables/supp-track3.tex`: Track 3 intensity controls (#4) for all nine paper settings: plan 6b GFP-intensity matching, '
            'the random same-size subset control (`gfp_size`) and 4-channel matching, plus the plan 2 ablation; XGB under v2.',
            '- `tables/supp-heldout.tex`: Track 2 held-out genes (#3).',
            '- `figures/lacoste-xgb.*`, `figures/lacoste-pa.*`: original Fig. 8 (Lacoste label violins) regenerated with v2 scores and the authors\' L0 labels.',
            '- `figures/channel-attribution.*`, `tables/supp-channel-importance.tex`: channel attribution (#21) on the any-available cohort, with CellProfiler ALL gain shares.',
            '- `figures/paired-cells.*`: paired reference/variant cell panels (#20, already v2).',
            '- Evidence only: `rank-grid-v2/` (#10 HPA-vs-detection rank comparison on the 10-setting SubCell channel grid under v2).', '',
            '### Track 3 headline (XGB pooled Šidák hit %, v2)', '', track3_table(tab), '',
            '## Unchanged', '', '- Fig. 1 overview schematic and the observed-plate figure (not numerical / protocol independent); allele inventory table.', '']
    a.output.write_text('\n'.join(out) + '\n')
    print('wrote', a.output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
