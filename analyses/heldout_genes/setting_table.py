#!/usr/bin/env python3
"""Issue #3: Table-1-style summary of a ``run_setting_reports.py`` report set (all genes, protocol v2).

Selection logic follows issue #28's Table 1 (``paper/items/paper_tables.py``, ``table1_frame``):
any-available cohort for detection, scores, controls and L0_author labels; complete pairs
(``complete_pair_any``) for ClinVar. Per task and setting:

* score metric (XGB mean T4 AUROC, PA normalized mAP), pooled and gene-macro, gene-bootstrap CIs;
* Šidák hits, gene-macro hit rate [CI]; strict-rule hits (complete_pair_all); control hit rates;
* ClinVar: hit-level Fisher p, pooled AUROC of the score, within-gene (stratified) AUROC and permutation p;
* L0_author recall, precision, F1, AUROC, AP with gene-clustered CIs;
* HPA (``--hpa LABEL DIR CHANNEL``): mean display normalized mAP with the #7/#28 gene bootstrap
  (2,000 draws, seed 0) and significant locations.

``--setting REP CHANNEL LABEL`` names and orders the rows. Writes table.csv, hpa.csv, table.md.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

SPERM_TAIL = ('End-piece', 'Mid-piece', 'Principal-piece')


def load(d: Path) -> dict[str, pd.DataFrame]:
    f = {}
    for task in ['xgb', 'pa']:
        for name in ['hit-rate-table', 'binary-statistics']:
            f[f'{task}/{name}'] = pd.read_csv(d / task / f'{name}.csv')
    for name, path in [('balanced', 'gene-balanced/balanced-metrics.csv'), ('within', 'gene-balanced/clinical-within-gene.csv'),
                       ('labels', 'label-metrics/label-metrics.csv'), ('control', 'comparison/control-validation.csv'),
                       ('clinvar', 'comparison/clinvar.csv')]:
        f[name] = pd.read_csv(d / path)
    return f


def one(frame: pd.DataFrame, **match):
    rows = frame
    for key, value in match.items():
        rows = rows[rows[key] == value]
    if len(rows) != 1:
        raise ValueError(f'expected one row for {match}, found {len(rows)}')
    return rows.iloc[0]


def row_for(f, rep: str, ch: str, label: str) -> dict:
    row = {'setting': label, 'representation': rep, 'channel': ch}
    k = dict(representation=rep, channel=ch)
    for task, metric in [('xgb', 'xgb_AUROC_mean'), ('pa', 'pa_mAP_norm_mean')]:
        hr = one(f[f'{task}/hit-rate-table'], cohort='any_available', **k)
        gm = one(f['balanced'], task=task, metric='hit_rate', population='ANY_available', weighting='gene_macro', **k)
        sc = one(f['balanced'], task=task, metric=metric, population='any_available', weighting='gene_macro', **k)
        sp = one(f['balanced'], task=task, metric=metric, population='any_available', weighting='pooled', **k)
        ctrl = one(f['control'], task=task, rule='sidak', pair_name='pooled', **k)
        sctrl = one(f['control'], task=task, rule='strict', pair_name='pooled', **k)
        st = one(f[f'{task}/hit-rate-table'], cohort='complete_pair_all', **k)
        b = one(f[f'{task}/binary-statistics'], predictor='clinvar', cohort='complete_pair_any', **k)
        w = one(f['within'], task=task, predictor='clinvar', tier='coarse', cohort='ANY_complete_pair', **k)
        cv = one(f['clinvar'], task=task, condition='v2-sidak', cohort='complete_pair_any', **k)
        lab = one(f['labels'], task=task, cohort='any_available', tier='L0_author', **k)
        row.update({
            f'{task}_n': int(hr.n_alleles), f'{task}_hits': int(hr.n_hits), f'{task}_hit_rate': float(hr.hit_fraction),
            f'{task}_hit_rate_gene_macro': gm.estimate, f'{task}_hit_rate_gene_macro_lo': gm.gene_boot_lo,
            f'{task}_hit_rate_gene_macro_hi': gm.gene_boot_hi,
            f'{task}_score_gene_macro': sc.estimate, f'{task}_score_gene_macro_lo': sc.gene_boot_lo, f'{task}_score_gene_macro_hi': sc.gene_boot_hi,
            f'{task}_score_pooled': sp.estimate, f'{task}_score_pooled_lo': sp.gene_boot_lo, f'{task}_score_pooled_hi': sp.gene_boot_hi,
            f'{task}_control_hit_rate': ctrl.rate, f'{task}_control_hits': int(ctrl.n_hits), f'{task}_control_units': int(ctrl.n_units),
            f'{task}_strict_n': int(st.n_alleles), f'{task}_strict_hits': int(st.n_hits), f'{task}_strict_hit_rate': st.hit_fraction,
            f'{task}_strict_control_hit_rate': sctrl.rate,
            f'{task}_clinvar_TP': int(b.TP), f'{task}_clinvar_FP': int(b.FP), f'{task}_clinvar_fisher_p': b.fisher_p,
            f'{task}_clinvar_labelled': int(b.labelled_alleles), f'{task}_clinvar_pooled_AUROC': cv.pooled_score_AUROC,
            f'{task}_clinvar_within_AUROC': w.stratified_AUROC, f'{task}_clinvar_within_p': w.stratified_AUROC_perm_p,
            f'{task}_clinvar_within_genes': w.informative_genes,
        })
        row.update({f'{task}_L0_{x}': lab[x] for x in ['TP', 'n_pos', 'FP', 'n_neg', 'recall', 'recall_lo', 'recall_hi', 'precision',
                                                         'precision_lo', 'precision_hi', 'F1', 'F1_lo', 'F1_hi', 'AUROC', 'AUROC_lo',
                                                         'AUROC_hi', 'AP', 'AP_lo', 'AP_hi', 'AUROC_perm_p']})
    return row


def hpa_bootstrap(query_ap: dict, display: dict, n_boot=2000, seed=0):
    """Gene-bootstrap of the mean display normalized mAP, as #7 / #28 (``paper_figures.hpa_bootstrap``)."""
    keys = list(query_ap)
    display_locs = sorted(display[keys[0]]['hpa_location'])
    ref = query_ap[keys[0]][['Metadata_symbol', 'Metadata_hpa_locations']].sort_values(['Metadata_symbol', 'Metadata_hpa_locations'])
    for key in keys:
        assert sorted(display[key]['hpa_location']) == display_locs, key
        other = query_ap[key][['Metadata_symbol', 'Metadata_hpa_locations']].sort_values(['Metadata_symbol', 'Metadata_hpa_locations'])
        assert other.reset_index(drop=True).equals(ref.reset_index(drop=True)), key
    ref = ref[ref['Metadata_hpa_locations'].isin(display_locs)].reset_index(drop=True)
    genes = sorted(ref['Metadata_symbol'].unique())
    g_idx = np.array([genes.index(g) for g in ref['Metadata_symbol']])
    l_idx = np.array([display_locs.index(loc) for loc in ref['Metadata_hpa_locations']])
    n_genes, n_locs = len(genes), len(display_locs)
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n_genes, np.full(n_genes, 1 / n_genes), size=n_boot).astype(float)
    weights_q = weights[:, g_idx]
    onehot = np.zeros((len(ref), n_locs))
    onehot[np.arange(len(ref)), l_idx] = 1
    den = weights_q @ onehot

    def score(apv, wq, d):
        num = (wq * apv) @ onehot
        with np.errstate(invalid='ignore', divide='ignore'):
            loc = num / d
        return np.nanmean(np.clip(loc, 0, None), axis=-1)
    out = {}
    for key in keys:
        apv = ref.merge(query_ap[key], on=['Metadata_symbol', 'Metadata_hpa_locations'], how='left')['normalized_average_precision'].to_numpy()
        point = score(apv[None], np.ones((1, len(ref))), np.ones((1, len(ref))) @ onehot)[0]
        assert abs(point - display[key]['display_mAP_hpa_norm'].mean()) < 1e-9, (key, point)
        b = score(apv[None], weights_q, den)
        out[key] = (float(point), float(np.quantile(b, .025)), float(np.quantile(b, .975)))
    return out


def hpa_frame(sources) -> pd.DataFrame:
    display, query = {}, {}
    for label, d, ch in sources:
        dc = pd.read_csv(Path(d) / 'display.csv')
        display[label] = dc[dc.channel == ch]
        query[label] = pd.read_parquet(Path(d) / f'{ch}-query-ap.parquet')
    ci = hpa_bootstrap(query, display)
    rows = []
    for label, dc in display.items():
        sig = dc[dc.below_corrected_p_hpa]
        rows.append({'setting': label, 'locations': len(dc), 'mean_display': ci[label][0], 'ci_lo': ci[label][1], 'ci_hi': ci[label][2],
                     'significant': len(sig), 'significant_locations': ';'.join(sorted(sig.hpa_location.str.split('_').str[0]))})
    return pd.DataFrame(rows)


def f3(v, lo=None, hi=None, d=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '–'
    return f'{v:.{d}f}' + (f' [{lo:.{d}f}, {hi:.{d}f}]' if lo is not None and hi is not None and not pd.isna(lo) else '')


def pct(v, lo=None, hi=None):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '–'
    return f'{100 * v:.1f}%' + (f' [{100 * lo:.0f}–{100 * hi:.0f}]' if lo is not None and hi is not None else '')


def pv(p):
    return '–' if p is None or (isinstance(p, float) and math.isnan(p)) else ('<0.001' if p < 0.001 else f'{p:.3f}')


def markdown(table: pd.DataFrame, hpa: pd.DataFrame | None) -> str:
    lines = []
    for task, metric in [('xgb', 'mean T4 AUROC'), ('pa', 'norm. mAP')]:
        lines += [f'#### {task.upper()} (any-available n = {int(table[f"{task}_n"].iloc[0])}; ClinVar complete pairs, labelled n = '
                  f'{int(table[f"{task}_clinvar_labelled"].iloc[0])})', '',
                  f'| Setting | {metric} gene-macro [CI] / pooled | Šidák hits | gene-macro hit rate [CI] | strict hits | control Šidák / strict | '
                  'ClinVar P/B hits (Fisher p) | ClinVar AUROC pooled | within gene (perm p) | L0 recall | L0 precision [CI] | L0 F1 | L0 AUROC [CI] | L0 AP [CI] |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for r in table.to_dict('records'):
            g = lambda c: r[f'{task}_{c}']  # noqa: E731
            lines.append(
                f"| {r['setting']} | {f3(g('score_gene_macro'), g('score_gene_macro_lo'), g('score_gene_macro_hi'))} / {f3(g('score_pooled'))} | "
                f"{g('hits')} ({pct(g('hit_rate'))}) | {pct(g('hit_rate_gene_macro'), g('hit_rate_gene_macro_lo'), g('hit_rate_gene_macro_hi'))} | "
                f"{g('strict_hits')}/{g('strict_n')} ({pct(g('strict_hit_rate'))}) | {pct(g('control_hit_rate'))} / {pct(g('strict_control_hit_rate'))} | "
                f"{g('clinvar_TP')}/{g('clinvar_FP')} ({pv(g('clinvar_fisher_p'))}) | {f3(g('clinvar_pooled_AUROC'))} | "
                f"{f3(g('clinvar_within_AUROC'))} ({pv(g('clinvar_within_p'))}) | {int(g('L0_TP'))}/{int(g('L0_n_pos'))} | "
                f"{f3(g('L0_precision'), g('L0_precision_lo'), g('L0_precision_hi'), 2)} | {f3(g('L0_F1'), d=2)} | "
                f"{f3(g('L0_AUROC'), g('L0_AUROC_lo'), g('L0_AUROC_hi'), 2)} | {f3(g('L0_AP'), g('L0_AP_lo'), g('L0_AP_hi'), 2)} |")
        lines.append('')
    if hpa is not None:
        lines += ['#### HPA localization retrieval (T4 reference cells)', '', '| Setting | mean norm. mAP [gene-bootstrap CI] | significant locations |',
                  '|---|---|---|']
        for r in hpa.itertuples():
            lines.append(f'| {r.setting} | {f3(r.mean_display, r.ci_lo, r.ci_hi)} | {r.significant}/{r.locations} |')
    return '\n'.join(lines) + '\n'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reports', type=Path, required=True)
    ap.add_argument('--setting', nargs=3, action='append', required=True, metavar=('REP', 'CHANNEL', 'LABEL'))
    ap.add_argument('--hpa', nargs=3, action='append', default=[], metavar=('LABEL', 'DIR', 'CHANNEL'))
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    f = load(a.reports)
    table = pd.DataFrame([row_for(f, rep, ch, label) for rep, ch, label in a.setting])
    hpa = hpa_frame(a.hpa) if a.hpa else None
    a.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.output / 'table.csv', index=False)
    if hpa is not None:
        hpa.to_csv(a.output / 'hpa.csv', index=False)
    md = markdown(table, hpa)
    (a.output / 'table.md').write_text(md)
    (a.output / 'inputs.json').write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1) + '\n')
    print(md)


if __name__ == '__main__':
    main()
