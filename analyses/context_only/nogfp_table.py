#!/usr/bin/env python3
"""Issue #29: GFP vs ALL vs NOGFP table (protocol v2), with an exact check against issue #28's Table 1.

Inputs are completed reports only (nothing is rescored):

* ``--reports DIR``: ``run_nogfp_reports.py`` output (#28's ``main`` set + NOGFP; 22/32/27/31).
* ``--table1 CSV``: #28 ``paper-v2/tables/table1.csv``. Every GFP and ALL row built here is compared
  with it cell by cell. Benjamini-Hochberg q-values are taken across all reported settings, so adding
  the four NOGFP settings changes them by construction; they are compared separately and reported.
* ``--hpa REP CHANNEL DIR``: 21_evaluate_features HPA outputs (``display.csv``, ``<CHANNEL>-query-ap.parquet``).

Table 1 columns are built with the same selection logic as #28 (``paper/items/paper_tables.py``,
``table1_frame``): any-available cohort for detection, scores and L0_author labels; complete pairs
(``complete_pair_any``) for ClinVar. Added columns:

* strict rule (hit in every retained batch, complete_pair_all) hit rate and control rate (#28 supp-strict);
* ClinVar pooled AUROC of the continuous score and within-gene permutation p-values (complete pairs);
* L0_author recall, F1 and AP with their gene-clustered CIs;
* HPA mean display normalized mAP with the gene-bootstrap CI of #7/#28 (2,000 draws, seed 0) and the
  significant locations (BH, as in 21_evaluate_features);
* overlap of Šidák hits with the GFP-only setting of the same representation (any-available cohort).

Writes ``table.csv``, ``hpa.csv``, ``overlap.csv``, ``reproduction.json`` and ``table.md``.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

REPS = {'cellprofiler': 'CellProfiler', 'vit': 'MorphEM', 'dino_vits16': 'DINOv3 ViT-S', 'dino_vitb16': 'DINOv3 ViT-B'}
CHANNELS = ['GFP', 'ALL', 'NOGFP']
T1_NAMES = {('vit', 'ALL'): 'MorphEM ALL', ('vit', 'GFP'): 'MorphEM GFP', ('dino_vits16', 'ALL'): 'DINOv3 ViT-S ALL',
            ('dino_vits16', 'GFP'): 'DINOv3 ViT-S GFP', ('dino_vitb16', 'ALL'): 'DINOv3 ViT-B ALL',
            ('dino_vitb16', 'GFP'): 'DINOv3 ViT-B GFP', ('cellprofiler', 'ALL'): 'CellProfiler ALL',
            ('cellprofiler', 'GFP'): 'CellProfiler GFP'}
SPERM_TAIL = ('End-piece', 'Mid-piece', 'Principal-piece')


def load(d: Path) -> dict[str, pd.DataFrame]:
    """Frames of one report directory (as #28 ``paper_tables.load_report_set``)."""
    f = {}
    for task in ['xgb', 'pa']:
        for name in ['hit-rate-table', 'binary-statistics', 'continuous-statistics']:
            f[f'{task}/{name}'] = pd.read_csv(d / task / f'{name}.csv')
    for name, path in [('balanced', 'gene-balanced/balanced-metrics.csv'), ('within', 'gene-balanced/clinical-within-gene.csv'),
                       ('labels', 'label-metrics/label-metrics.csv'), ('control', 'comparison/control-validation.csv'),
                       ('hits', 'comparison/hit-rates.csv'), ('clinvar', 'comparison/clinvar.csv')]:
        f[name] = pd.read_csv(d / path)
    f['calls'] = pd.read_parquet(d / 'comparison/calls.parquet')
    return f


def one(frame: pd.DataFrame, **match):
    rows = frame
    for key, value in match.items():
        rows = rows[rows[key] == value]
    if len(rows) != 1:
        raise ValueError(f'expected one row for {match}, found {len(rows)}')
    return rows.iloc[0]


def row_for(f, rep: str, ch: str) -> dict:
    """Table 1 columns (as #28 ``table1_frame``) plus the issue #29 additions."""
    row = {'representation': rep, 'channel': ch}
    k = dict(representation=rep, channel=ch)
    for task, metric in [('xgb', 'xgb_AUROC_mean'), ('pa', 'pa_mAP_norm_mean')]:
        hr = one(f[f'{task}/hit-rate-table'], cohort='any_available', **k)
        row[f'{task}_n'] = int(hr.n_alleles)
        row[f'{task}_hits'] = int(hr.n_hits)
        row[f'{task}_hit_rate'] = float(hr.hit_fraction)
        gm = one(f['balanced'], task=task, metric='hit_rate', population='ANY_available', weighting='gene_macro', **k)
        row.update({f'{task}_hit_rate_gene_macro': gm.estimate, f'{task}_hit_rate_gene_macro_lo': gm.gene_boot_lo,
                    f'{task}_hit_rate_gene_macro_hi': gm.gene_boot_hi})
        sc = one(f['balanced'], task=task, metric=metric, population='any_available', weighting='gene_macro', **k)
        row.update({f'{task}_score_gene_macro': sc.estimate, f'{task}_score_gene_macro_lo': sc.gene_boot_lo,
                    f'{task}_score_gene_macro_hi': sc.gene_boot_hi})
        sp = one(f['balanced'], task=task, metric=metric, population='any_available', weighting='pooled', **k)
        row.update({f'{task}_score_pooled': sp.estimate, f'{task}_score_pooled_lo': sp.gene_boot_lo,
                    f'{task}_score_pooled_hi': sp.gene_boot_hi})
        ctrl = one(f['control'], task=task, rule='sidak', pair_name='pooled', **k)
        row[f'{task}_control_hit_rate'] = ctrl.rate
        row[f'{task}_control_units'] = int(ctrl.n_units)
        row[f'{task}_control_hits'] = int(ctrl.n_hits)
        b = one(f[f'{task}/binary-statistics'], predictor='clinvar', cohort='complete_pair_any', **k)
        row.update({f'{task}_clinvar_TP': int(b.TP), f'{task}_clinvar_FP': int(b.FP), f'{task}_clinvar_precision': b.precision,
                    f'{task}_clinvar_F1': b.F1, f'{task}_clinvar_fisher_p': b.fisher_p, f'{task}_clinvar_fisher_q': b.fisher_q,
                    f'{task}_clinvar_labelled': int(b.labelled_alleles)})
        w = one(f['within'], task=task, predictor='clinvar', tier='coarse', cohort='ANY_complete_pair', **k)
        row.update({f'{task}_clinvar_within_p': w.within_TP_perm_p, f'{task}_clinvar_within_q': w.within_TP_perm_q,
                    f'{task}_clinvar_within_genes': w.informative_genes,
                    f'{task}_clinvar_score_within_AUROC': w.stratified_AUROC, f'{task}_clinvar_score_within_q': w.stratified_AUROC_perm_q,
                    f'{task}_clinvar_score_within_p': w.stratified_AUROC_perm_p})
        lab = one(f['labels'], task=task, cohort='any_available', tier='L0_author', **k)
        row.update({f'{task}_L0_pos_called': int(lab.TP), f'{task}_L0_pos': int(lab.n_pos),
                    f'{task}_L0_precision': lab.precision, f'{task}_L0_AUROC': lab.AUROC,
                    f'{task}_L0_AUROC_lo': lab.AUROC_lo, f'{task}_L0_AUROC_hi': lab.AUROC_hi})
        # issue #29 additions
        row.update({f'{task}_L0_{x}': lab[x] for x in ['recall', 'recall_lo', 'recall_hi', 'precision_lo', 'precision_hi', 'F1', 'F1_lo',
                                                         'F1_hi', 'AP', 'AP_lo', 'AP_hi', 'AUROC_perm_p', 'FP', 'n_neg']})
        cv = one(f['clinvar'], task=task, condition='v2-sidak', cohort='complete_pair_any', **k)
        row.update({f'{task}_clinvar_pooled_AUROC': cv.pooled_score_AUROC, f'{task}_clinvar_n_pathogenic': int(cv.n_pathogenic),
                    f'{task}_clinvar_n_benign': int(cv.n_benign)})
        st = one(f[f'{task}/hit-rate-table'], cohort='complete_pair_all', **k)
        sctrl = one(f['control'], task=task, rule='strict', pair_name='pooled', **k)
        row.update({f'{task}_strict_n': int(st.n_alleles), f'{task}_strict_hits': int(st.n_hits), f'{task}_strict_hit_rate': st.hit_fraction,
                    f'{task}_strict_control_hit_rate': sctrl.rate})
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


def hpa_frame(sources: list[tuple[str, str, Path]]) -> pd.DataFrame:
    display, query = {}, {}
    for rep, ch, d in sources:
        dc = pd.read_csv(d / 'display.csv')
        display[rep, ch] = dc[dc.channel == ch]
        query[rep, ch] = pd.read_parquet(d / f'{ch}-query-ap.parquet')
    ci = hpa_bootstrap(query, display)
    rows = []
    for key, dc in display.items():
        sig = dc[dc.below_corrected_p_hpa]
        no_sperm = dc[~dc.hpa_location.str.split('_').str[0].isin(SPERM_TAIL)]
        rows.append({'representation': key[0], 'channel': key[1], 'locations': len(dc), 'mean_display': ci[key][0],
                     'ci_lo': ci[key][1], 'ci_hi': ci[key][2], 'significant': len(sig),
                     'significant_mean': sig.display_mAP_hpa_norm.mean() if len(sig) else float('nan'),
                     'significant_locations': ';'.join(sorted(sig.hpa_location.str.split('_').str[0])),
                     'significant_no_sperm': int(no_sperm.below_corrected_p_hpa.sum()), 'locations_no_sperm': len(no_sperm)})
    return pd.DataFrame(rows)


def overlap_frame(calls: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for task in ['xgb', 'pa']:
        cc = calls[(calls.task == task) & (calls.condition == 'v2-sidak') & (calls.cohort == 'any_available')]
        for rep in REPS:
            sub = {ch: cc[(cc.representation == rep) & (cc.channel == ch)] for ch in CHANNELS}
            support = {ch: set(s.allele) for ch, s in sub.items()}
            hits = {ch: set(s.allele[s.hit]) for ch, s in sub.items()}
            if not support['GFP'] == support['ALL'] == support['NOGFP']:
                raise ValueError(f'{task} {rep}: cohort differs between channels')
            n = len(support['GFP'])
            for ch in ['ALL', 'NOGFP']:
                x, g = hits[ch], hits['GFP']
                both, union = len(x & g), len(x | g)
                rows.append({'task': task, 'representation': rep, 'channel': ch, 'n_alleles': n, 'hits': len(x), 'gfp_hits': len(g),
                             'both': both, 'jaccard': both / union if union else float('nan'),
                             'share_of_hits_in_gfp': both / len(x) if x else float('nan'),
                             'share_of_gfp_recovered': both / len(g) if g else float('nan'),
                             'expected_both_if_independent': len(x) * len(g) / n})
    return pd.DataFrame(rows)


def reproduce(table: pd.DataFrame, table1: pd.DataFrame) -> dict:
    """Cell-by-cell comparison of the GFP/ALL rows with #28 Table 1."""
    t1 = table1.set_index(['representation', 'channel'])
    cols = [c for c in t1.columns if c.startswith(('xgb_', 'pa_')) and not c.endswith('_available')]
    exact, differs, q_changed = [], [], {}
    for key, name in T1_NAMES.items():
        ref = t1.loc[key]
        assert ref.setting == name, (key, ref.setting)
        new = table.set_index(['representation', 'channel']).loc[key]
        for c in cols:
            a, b = ref[c], new[c]
            if (pd.isna(a) and pd.isna(b)) or a == b:
                exact.append((name, c))
            elif c.endswith('_q'):
                q_changed.setdefault(c, []).append({'setting': name, 'table1': float(a), 'here': float(b)})
            else:
                differs.append({'setting': name, 'column': c, 'table1': a, 'here': b})
    return {'settings': list(T1_NAMES.values()), 'columns_compared': len(cols), 'cells_exact': len(exact),
            'cells_differing_non_q': differs, 'pass': not differs,
            'bh_q_columns_changed_by_family_size': {c: v for c, v in q_changed.items()},
            'note': 'BH q-values are taken across all settings in the report (Table 1: 22 settings; here 26), so they change '
                    'by construction; every other Table 1 column must be identical.'}


def f3(v, lo=None, hi=None, d=3):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '–'
    s = f'{v:.{d}f}'
    return s + (f' [{lo:.{d}f}, {hi:.{d}f}]' if lo is not None and hi is not None else '')


def pct(v, lo=None, hi=None):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '–'
    return f'{100 * v:.1f}%' + (f' [{100 * lo:.0f}–{100 * hi:.0f}]' if lo is not None and hi is not None else '')


def pv(p):
    return '–' if p is None or (isinstance(p, float) and math.isnan(p)) else ('<0.001' if p < 0.001 else f'{p:.3f}')


def markdown(table: pd.DataFrame, hpa: pd.DataFrame, overlap: pd.DataFrame) -> str:
    lines = []
    for task, metric in [('xgb', 'mean T4 AUROC'), ('pa', 'mean norm. mAP')]:
        t = table
        n = int(t[f'{task}_n'].iloc[0])
        nc = int(t[f'{task}_clinvar_labelled'].iloc[0])
        lines += [f'#### {task.upper()}: detection and score (any-available, n = {n}); ClinVar on complete pairs (labelled n = {nc})', '',
                  f'| Setting | {metric}: pooled / gene-macro [CI] | Šidák hits (rate) | gene-macro hit rate [CI] | strict hits (rate) | '
                  'control Šidák / strict | ClinVar hits P/B (Fisher p) | ClinVar AUROC pooled | ClinVar AUROC within gene (perm p) | '
                  'hit overlap with GFP: both / Jaccard |',
                  '|---|---|---|---|---|---|---|---|---|---|']
        for r in t.itertuples():
            r = r._asdict()
            ov = overlap[(overlap.task == task) & (overlap.representation == r['representation']) & (overlap.channel == r['channel'])]
            ovs = '–' if ov.empty else f"{int(ov.both.iloc[0])} / {ov.jaccard.iloc[0]:.2f}"
            lines.append(
                f"| {REPS[r['representation']]} {r['channel']} | {f3(r[f'{task}_score_pooled'])} / "
                f"{f3(r[f'{task}_score_gene_macro'], r[f'{task}_score_gene_macro_lo'], r[f'{task}_score_gene_macro_hi'])} | "
                f"{r[f'{task}_hits']} ({pct(r[f'{task}_hit_rate'])}) | "
                f"{pct(r[f'{task}_hit_rate_gene_macro'], r[f'{task}_hit_rate_gene_macro_lo'], r[f'{task}_hit_rate_gene_macro_hi'])} | "
                f"{r[f'{task}_strict_hits']}/{r[f'{task}_strict_n']} ({pct(r[f'{task}_strict_hit_rate'])}) | "
                f"{pct(r[f'{task}_control_hit_rate'])} / {pct(r[f'{task}_strict_control_hit_rate'])} | "
                f"{r[f'{task}_clinvar_TP']}/{r[f'{task}_clinvar_FP']} ({pv(r[f'{task}_clinvar_fisher_p'])}) | "
                f"{f3(r[f'{task}_clinvar_pooled_AUROC'])} | "
                f"{f3(r[f'{task}_clinvar_score_within_AUROC'])} ({pv(r[f'{task}_clinvar_score_within_p'])}) | {ovs} |")
        lines += ['', f'#### {task.upper()}: Lacoste L0_author labels (any-available; 9 positives)', '',
                  '| Setting | recall [CI] | precision [CI] | F1 [CI] | AUROC [CI] (perm p) | AP [CI] |', '|---|---|---|---|---|---|']
        for r in t.itertuples():
            r = r._asdict()
            lines.append(
                f"| {REPS[r['representation']]} {r['channel']} | {r[f'{task}_L0_pos_called']}/{r[f'{task}_L0_pos']}: "
                f"{f3(r[f'{task}_L0_recall'], r[f'{task}_L0_recall_lo'], r[f'{task}_L0_recall_hi'], 2)} | "
                f"{f3(r[f'{task}_L0_precision'], r[f'{task}_L0_precision_lo'], r[f'{task}_L0_precision_hi'], 2)} | "
                f"{f3(r[f'{task}_L0_F1'], r[f'{task}_L0_F1_lo'], r[f'{task}_L0_F1_hi'], 2)} | "
                f"{f3(r[f'{task}_L0_AUROC'], r[f'{task}_L0_AUROC_lo'], r[f'{task}_L0_AUROC_hi'], 2)} ({pv(r[f'{task}_L0_AUROC_perm_p'])}) | "
                f"{f3(r[f'{task}_L0_AP'], r[f'{task}_L0_AP_lo'], r[f'{task}_L0_AP_hi'], 2)} |")
        lines.append('')
    lines += ['#### HPA localization retrieval (T4 reference cells; protocol-independent)', '',
              '| Setting | mean norm. mAP [gene-bootstrap CI] | significant locations |', '|---|---|---|']
    for r in hpa.itertuples():
        names = r.significant_locations.replace(';', ', ') if r.significant else ''
        lines.append(f'| {REPS[r.representation]} {r.channel} | {f3(r.mean_display, r.ci_lo, r.ci_hi)} | {r.significant}/{r.locations}'
                     + (f' ({names})' if names else '') + ' |')
    return '\n'.join(lines) + '\n'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--reports', type=Path, required=True)
    ap.add_argument('--table1', type=Path, required=True)
    ap.add_argument('--hpa', nargs=3, action='append', default=[], metavar=('REP', 'CHANNEL', 'DIR'))
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    f = load(a.reports)
    table = pd.DataFrame([row_for(f, rep, ch) for rep in REPS for ch in CHANNELS])
    check = reproduce(table, pd.read_csv(a.table1))
    hpa = hpa_frame([(rep, ch, Path(d)) for rep, ch, d in a.hpa])
    hpa['_o'] = [list(REPS).index(r) * 3 + CHANNELS.index(c) for r, c in zip(hpa.representation, hpa.channel)]
    hpa = hpa.sort_values('_o').drop(columns='_o')
    overlap = overlap_frame(f['calls'])
    a.output.mkdir(parents=True, exist_ok=True)
    table.to_csv(a.output / 'table.csv', index=False)
    hpa.to_csv(a.output / 'hpa.csv', index=False)
    overlap.to_csv(a.output / 'overlap.csv', index=False)
    (a.output / 'reproduction.json').write_text(json.dumps(check, indent=1, default=str) + '\n')
    md = markdown(table, hpa, overlap)
    (a.output / 'table.md').write_text(md)
    (a.output / 'inputs.json').write_text(json.dumps({k: str(v) for k, v in vars(a).items()}, indent=1) + '\n')
    print(md)
    print('Table 1 reproduction:', 'PASS' if check['pass'] else 'FAIL', f"({check['cells_exact']} exact cells;",
          f"{len(check['cells_differing_non_q'])} non-q differences; q columns changed: {sorted(check['bh_q_columns_changed_by_family_size'])})")
    raise SystemExit(0 if check['pass'] else 1)


if __name__ == '__main__':
    main()
