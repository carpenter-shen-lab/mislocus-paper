"""Issue #28: protocol-v2 paper tables (LaTeX + CSV) from completed, receipt-checked reports.

Every function takes already-loaded report frames and returns a tidy ``pandas.DataFrame``
(the CSV) and/or a LaTeX ``tabular`` string. Formatting follows the release-candidate tables
(booktabs, ``\\tiny``, ``tabcolsep`` 3pt). Nothing here recomputes a statistic: values are
read from the reports of ``run_reports.py`` (22/27/31/32) and only selected and formatted.

Clinical cohort (issue #39, 2026-11-17): the reports evaluate ClinVar on complete pairs. With MISLOCUS_CLINICAL_COHORT=any_available
(the default) ``load_report_set`` adds the same statistics on all available variants, computed from the report's own
clinical-alleles tables by ``prot_loc_benchmark.benchmark.clinical_cohort`` (BH over the report's settings, as the reports), and
``table1_frame`` reads those rows. complete_pair_any reproduces the earlier tables (sensitivity).
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import pandas as pd

import registry as R

PREDICTORS = [('alphamissense', 'AlphaMissense'), ('esm1b', 'ESM-1b'), ('revel', 'REVEL'), ('mutpred', 'MutPred2')]
CLINICAL_COHORT = os.environ.get('MISLOCUS_CLINICAL_COHORT', 'any_available')
if CLINICAL_COHORT not in ('any_available', 'complete_pair_any'):
    raise ValueError(CLINICAL_COHORT)
BINARY_COHORT = CLINICAL_COHORT                                                   # binary-statistics cohort
WITHIN_COHORT = {'any_available': 'ANY_available', 'complete_pair_any': 'ANY_complete_pair'}[CLINICAL_COHORT]   # clinical-within-gene


def _add_all_variant_rows(d: Path, frames: dict) -> None:
    """Binary and within-gene clinical rows on all available variants (cohort any_available / ANY_available)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
    import polars as pl
    from prot_loc_benchmark.benchmark.clinical_cohort import cohort_statistics
    within = []
    for task in ['xgb', 'pa']:
        path = d / task / 'clinical-alleles.parquet'
        if not path.is_file():
            continue
        a = pl.read_parquet(path)
        settings = list(a.select('representation', 'channel').unique(maintain_order=True).iter_rows())
        predictors = list(dict.fromkeys(a['predictor'].to_list()))
        pooled, w = cohort_statistics(a, task, 'any_available', settings, predictors)
        b = pooled.to_pandas().rename(columns={'n_labelled': 'labelled_alleles'})
        frames[f'{task}/continuous-statistics-allv'] = pooled.to_pandas()[['task', 'representation', 'channel', 'predictor', 'tier', 'n_pathogenic', 'n_benign', 'estimable', 'U', 'MWU_p', 'MWU_q']]
        frames[f'{task}/binary-statistics'] = pd.concat([frames[f'{task}/binary-statistics'], b[[c for c in b.columns if c in
                                                         frames[f'{task}/binary-statistics'].columns or c == 'labelled_alleles']]], ignore_index=True)
        within.append(w.to_pandas().assign(cohort='ANY_available'))
    if within and 'within' in frames:
        frames['within'] = pd.concat([frames['within']] + within, ignore_index=True)


# ----------------------------------------------------------------------------- formatting
def fmt_p(p, cap=1e-8) -> str:
    """p-values as in the paper tables: 3 decimals, small values as $m.m\\times10^{-k}$, capped as $<10^{-8}$."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return '--'
    p = float(p)
    if p < cap:
        return f'$<10^{{-{round(-math.log10(cap))}}}$'
    if p < 0.001:
        mantissa, exponent = f'{p:.1e}'.split('e')
        return f'${mantissa}\\times10^{{-{int(exponent[1:])}}}$'
    return f'{p:.3f}'


def fmt_pct(x, digits=1) -> str:
    return '--' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{100 * float(x):.{digits}f}\\%'


def fmt_ci_pct(est, lo, hi) -> str:
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (est, lo, hi)):
        return '--'
    return f'{100 * est:.0f} [{100 * lo:.0f}--{100 * hi:.0f}]'


def fmt_num(x, digits=3) -> str:
    return '--' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{float(x):.{digits}f}'


def fmt_ci(est, lo, hi, digits=3) -> str:
    if any(v is None or (isinstance(v, float) and math.isnan(v)) for v in (est, lo, hi)):
        return '--'
    return f'{est:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]'


def tex_escape(text: str) -> str:
    return str(text).replace('_', '\\_').replace('%', '\\%').replace('&', '\\&')


# ----------------------------------------------------------------------------- loading
def load_report_set(directory: Path) -> dict[str, pd.DataFrame]:
    """Frames of one ``run_reports.py`` output directory (missing parts are skipped)."""
    d = Path(directory)
    frames = {}
    for task in ['xgb', 'pa']:
        for name in ['hit-rate-table', 'binary-statistics', 'continuous-statistics']:
            path = d / task / f'{name}.csv'
            if path.is_file():
                frames[f'{task}/{name}'] = pd.read_csv(path)
    for name, path in [('balanced', 'gene-balanced/balanced-metrics.csv'), ('within', 'gene-balanced/clinical-within-gene.csv'),
                       ('clinical_balanced', 'gene-balanced/clinical-balanced.csv'), ('labels', 'label-metrics/label-metrics.csv'),
                       ('control', 'comparison/control-validation.csv'), ('hits', 'comparison/hit-rates.csv'),
                       ('clinvar', 'comparison/clinvar.csv')]:
        if (d / path).is_file():
            frames[name] = pd.read_csv(d / path)
    if CLINICAL_COHORT == 'any_available':
        _add_all_variant_rows(d, frames)
    return frames


def _one(frame: pd.DataFrame, **match):
    rows = frame
    for key, value in match.items():
        rows = rows[rows[key] == value]
    if len(rows) != 1:
        raise ValueError(f'expected one row for {match}, found {len(rows)}')
    return rows.iloc[0]


def _maybe(frame, **match):
    try:
        return _one(frame, **match)
    except (ValueError, KeyError):
        return None


# ----------------------------------------------------------------------------- Table 1
def table1_frame(f: dict[str, pd.DataFrame], settings=None) -> pd.DataFrame:
    """One row per setting: detection (pooled + gene-macro), control rate, score metric, ClinVar, L0 labels."""
    rows = []
    for s in settings or R.SETTINGS:
        row = {'group': s.group, 'setting': s.name, 'representation': s.representation, 'channel': s.channel}
        for task, metric in [('xgb', 'xgb_AUROC_mean'), ('pa', 'pa_mAP_norm_mean')]:
            hrt = f.get(f'{task}/hit-rate-table')
            have = hrt is not None and ((hrt.representation == s.representation) & (hrt.channel == s.channel)).any()
            degenerate = task == 'pa' and s.key in R.DEGENERATE_PA
            row[f'{task}_available'] = bool(have) and not degenerate
            if not have or degenerate:
                continue
            k = dict(representation=s.representation, channel=s.channel)
            hr = _one(hrt, cohort='any_available', **k)
            row[f'{task}_n'] = int(hr.n_alleles)
            row[f'{task}_hits'] = int(hr.n_hits)
            row[f'{task}_hit_rate'] = float(hr.hit_fraction)
            gm = _one(f['balanced'], task=task, metric='hit_rate', population='ANY_available', weighting='gene_macro', **k)
            row[f'{task}_hit_rate_gene_macro'] = gm.estimate
            row[f'{task}_hit_rate_gene_macro_lo'] = gm.gene_boot_lo
            row[f'{task}_hit_rate_gene_macro_hi'] = gm.gene_boot_hi
            sc = _one(f['balanced'], task=task, metric=metric, population='any_available', weighting='gene_macro', **k)
            row[f'{task}_score_gene_macro'] = sc.estimate
            row[f'{task}_score_gene_macro_lo'] = sc.gene_boot_lo
            row[f'{task}_score_gene_macro_hi'] = sc.gene_boot_hi
            sp = _one(f['balanced'], task=task, metric=metric, population='any_available', weighting='pooled', **k)
            row[f'{task}_score_pooled'] = sp.estimate
            ctrl = _one(f['control'], task=task, rule='sidak', pair_name='pooled', **k)
            row[f'{task}_control_hit_rate'] = ctrl.rate
            row[f'{task}_control_units'] = int(ctrl.n_units)
            b = _one(f[f'{task}/binary-statistics'], predictor='clinvar', cohort=BINARY_COHORT, **k)
            row.update({f'{task}_clinvar_TP': int(b.TP), f'{task}_clinvar_FP': int(b.FP), f'{task}_clinvar_precision': b.precision,
                        f'{task}_clinvar_F1': b.F1, f'{task}_clinvar_fisher_p': b.fisher_p, f'{task}_clinvar_fisher_q': b.fisher_q,
                        f'{task}_clinvar_labelled': int(b.labelled_alleles)})
            w = _one(f['within'], task=task, predictor='clinvar', tier='coarse', cohort=WITHIN_COHORT, **k)
            row.update({f'{task}_clinvar_within_p': w.within_TP_perm_p, f'{task}_clinvar_within_q': w.within_TP_perm_q,
                        f'{task}_clinvar_within_genes': w.informative_genes,
                        f'{task}_clinvar_score_within_AUROC': w.stratified_AUROC, f'{task}_clinvar_score_within_q': w.stratified_AUROC_perm_q})
            lab = _one(f['labels'], task=task, cohort='any_available', tier='L0_author', **k)
            row.update({f'{task}_L0_pos_called': int(lab.TP), f'{task}_L0_pos': int(lab.n_pos),
                        f'{task}_L0_precision': lab.precision, f'{task}_L0_AUROC': lab.AUROC,
                        f'{task}_L0_AUROC_lo': lab.AUROC_lo, f'{task}_L0_AUROC_hi': lab.AUROC_hi})
        rows.append(row)
    return pd.DataFrame(rows)


def _group_rows(frame, render, ncols):
    out = []
    for group, title in R.GROUPS.items():
        part = frame[frame.group == group]
        if part.empty:
            continue
        out.append(f'\\multicolumn{{{ncols}}}{{l}}{{\\textit{{{title}}}}} \\\\')
        out += [render(r) for _, r in part.iterrows()]
        out.append('\\midrule')
    out[-1] = '\\bottomrule'
    return out


def _cells(r, task, fields):
    if not r.get(f'{task}_available', False):
        return ['--'] * len(fields)
    return [fn(r) for fn in fields]


def table1a_tex(frame: pd.DataFrame) -> str:
    """Detection, controls, score metric and L0 author labels (XGB | PA)."""
    def block(task):
        return [lambda r, t=task: fmt_num(r[f'{t}_score_gene_macro']),
                lambda r, t=task: f"{100 * r[f'{t}_hit_rate']:.1f}",
                lambda r, t=task: fmt_ci_pct(r[f'{t}_hit_rate_gene_macro'], r[f'{t}_hit_rate_gene_macro_lo'], r[f'{t}_hit_rate_gene_macro_hi']),
                lambda r, t=task: f"{100 * r[f'{t}_control_hit_rate']:.1f}",
                lambda r, t=task: f"{int(r[f'{t}_L0_pos_called'])}/{int(r[f'{t}_L0_pos'])}",
                lambda r, t=task: fmt_num(r[f'{t}_L0_precision'], 2),
                lambda r, t=task: fmt_num(r[f'{t}_L0_AUROC'], 2)]
    head = [
        '\\begingroup', '\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{l|rrrrrrr|rrrrrrr}', '\\toprule',
        ' & \\multicolumn{7}{c|}{XGBoost} & \\multicolumn{7}{c}{PA} \\\\',
        '\\cmidrule(lr){2-8} \\cmidrule(lr){9-15}',
        ' & Score & \\multicolumn{3}{c}{\\v{S}id\\\'ak hits (\\%)} & \\multicolumn{3}{c|}{Expert (Lacoste)} & Score & '
        '\\multicolumn{3}{c}{\\v{S}id\\\'ak hits (\\%)} & \\multicolumn{3}{c}{Expert (Lacoste)} \\\\',
        '\\cmidrule(lr){3-5} \\cmidrule(lr){6-8} \\cmidrule(lr){10-12} \\cmidrule(lr){13-15}',
        'Setting & AUROC$_\\text{gm}$ & Pooled & Gene-balanced [CI] & Ctrl & called /9 & Prec. & AUROC & mAP$_\\text{gm}$ & Pooled & '
        'Gene-balanced [CI] & Ctrl & called /9 & Prec. & AUROC \\\\', '\\midrule']
    body = _group_rows(frame, lambda r: ' & '.join([tex_escape(r.setting), *_cells(r, 'xgb', block('xgb')),
                                                    *_cells(r, 'pa', block('pa'))]) + ' \\\\', 15)
    return '\n'.join(head + body + ['\\end{tabular}', '\\endgroup']) + '\n'


def table1b_tex(frame: pd.DataFrame) -> str:
    """ClinVar P/LP vs B/LB agreement of binary hits, pooled and within gene (XGB | PA)."""
    def block(task):
        return [lambda r, t=task: f"{100 * r[f'{t}_clinvar_precision']:.1f}\\%",
                lambda r, t=task: fmt_num(r[f'{t}_clinvar_F1']),
                lambda r, t=task: fmt_p(r[f'{t}_clinvar_fisher_q']),
                lambda r, t=task: fmt_p(r[f'{t}_clinvar_within_q'])]
    head = ['\\begingroup', '\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{l|rrrr|rrrr}', '\\toprule',
            ' & \\multicolumn{4}{c|}{XGBoost hits vs ClinVar} & \\multicolumn{4}{c}{PA hits vs ClinVar} \\\\',
            '\\cmidrule(lr){2-5} \\cmidrule(lr){6-9}',
            'Setting & Precision & $F_1$ & Fisher $p_\\text{BH}$ & Within-gene $p_\\text{BH}$ & Precision & $F_1$ & '
            'Fisher $p_\\text{BH}$ & Within-gene $p_\\text{BH}$ \\\\', '\\midrule']
    body = _group_rows(frame, lambda r: ' & '.join([tex_escape(r.setting), *_cells(r, 'xgb', block('xgb')),
                                                    *_cells(r, 'pa', block('pa'))]) + ' \\\\', 9)
    return '\n'.join(head + body + ['\\end{tabular}', '\\endgroup']) + '\n'


# ----------------------------------------------------------------------------- Table 2 (predictors)
def predictor_frame(f, cohort=BINARY_COHORT, within_cohort=WITHIN_COHORT, settings=None) -> pd.DataFrame:
    rows = []
    for s in settings or R.SETTINGS:
        for task in ['xgb', 'pa']:
            bs = f.get(f'{task}/binary-statistics')
            if bs is None or not ((bs.representation == s.representation) & (bs.channel == s.channel)).any():
                continue
            if task == 'pa' and s.key in R.DEGENERATE_PA:
                continue
            for predictor, label in PREDICTORS:
                k = dict(representation=s.representation, channel=s.channel)
                b = _one(bs, predictor=predictor, cohort=cohort, **k)
                w = _maybe(f['within'], task=task, predictor=predictor, tier='coarse', cohort=within_cohort, **k)
                rows.append(dict(group=s.group, setting=s.name, representation=s.representation, channel=s.channel, task=task,
                                 predictor=predictor, cohort=cohort, labelled=int(b.labelled_alleles), TP=int(b.TP), FP=int(b.FP),
                                 precision=b.precision, F1=b.F1, fisher_p=b.fisher_p, fisher_q=b.fisher_q,
                                 within_p=None if w is None else w.within_TP_perm_p, within_q=None if w is None else w.within_TP_perm_q))
    return pd.DataFrame(rows)


def predictor_tex(frame: pd.DataFrame, task: str, within: bool = True) -> str:
    sub = frame[frame.task == task]
    per = 3 if within else 2
    ncols = 1 + per * len(PREDICTORS)
    cols = 'l|' + '|'.join(['r' * per] * len(PREDICTORS))
    head = ['\\begingroup', '\\setlength{\\tabcolsep}{3pt}', f'\\begin{{tabular}}{{{cols}}}', '\\toprule',
            ' & ' + ' & '.join(f'\\multicolumn{{{per}}}{{c{"|" if i < len(PREDICTORS) - 1 else ""}}}{{{label}}}'
                               for i, (_, label) in enumerate(PREDICTORS)) + ' \\\\',
            ' '.join(f'\\cmidrule(lr){{{2 + per * i}-{1 + per * (i + 1)}}}' for i in range(len(PREDICTORS))),
            'Setting & ' + ' & '.join(['$F_1$ & $p_\\text{BH}$' + (' & within $p_\\text{BH}$' if within else '')] * len(PREDICTORS)) + ' \\\\',
            '\\midrule']
    settings = sub.drop_duplicates('setting')[['group', 'setting']]

    def render(r):
        cells = [tex_escape(r.setting)]
        for predictor, _ in PREDICTORS:
            x = _one(sub, setting=r.setting, predictor=predictor)
            cells += [fmt_num(x.F1), fmt_p(x.fisher_q)] + ([fmt_p(x.within_q)] if within else [])
        return ' & '.join(cells) + ' \\\\'
    body = _group_rows(settings, render, ncols)
    return '\n'.join(head + body + ['\\end{tabular}', '\\endgroup']) + '\n'


# ----------------------------------------------------------------------------- strict (complete-pair ALL) table
def strict_frame(f, settings=None) -> pd.DataFrame:
    rows = []
    for s in settings or R.SETTINGS:
        row = {'group': s.group, 'setting': s.name, 'representation': s.representation, 'channel': s.channel}
        for task in ['xgb', 'pa']:
            hrt = f.get(f'{task}/hit-rate-table')
            if hrt is None or not ((hrt.representation == s.representation) & (hrt.channel == s.channel)).any() or (
                    task == 'pa' and s.key in R.DEGENERATE_PA):
                row[f'{task}_available'] = False
                continue
            row[f'{task}_available'] = True
            k = dict(representation=s.representation, channel=s.channel)
            hr = _one(hrt, cohort='complete_pair_all', **k)
            gm = _one(f['balanced'], task=task, metric='hit_rate', population='ALL_every_retained_batch', weighting='gene_macro', **k)
            sc = _one(f['balanced'], task=task, metric='xgb_AUROC_mean' if task == 'xgb' else 'pa_mAP_norm_mean',
                      population='complete_pair', weighting='pooled', **k)
            b = _one(f[f'{task}/binary-statistics'], predictor='clinvar', cohort='complete_pair_all', **k)
            ctrl = _one(f['control'], task=task, rule='strict', pair_name='pooled', **k)
            row.update({f'{task}_n': int(hr.n_alleles), f'{task}_hits': int(hr.n_hits), f'{task}_hit_rate': hr.hit_fraction,
                        f'{task}_hit_rate_gene_macro': gm.estimate, f'{task}_hit_rate_gene_macro_lo': gm.gene_boot_lo,
                        f'{task}_hit_rate_gene_macro_hi': gm.gene_boot_hi, f'{task}_score_pooled': sc.estimate,
                        f'{task}_control_hit_rate': ctrl.rate, f'{task}_clinvar_precision': b.precision, f'{task}_clinvar_F1': b.F1,
                        f'{task}_clinvar_fisher_q': b.fisher_q})
        rows.append(row)
    return pd.DataFrame(rows)


def strict_tex(frame: pd.DataFrame) -> str:
    def block(task):
        return [lambda r, t=task: str(int(r[f'{t}_hits'])), lambda r, t=task: f"{100 * r[f'{t}_hit_rate']:.1f}",
                lambda r, t=task: fmt_ci_pct(r[f'{t}_hit_rate_gene_macro'], r[f'{t}_hit_rate_gene_macro_lo'], r[f'{t}_hit_rate_gene_macro_hi']),
                lambda r, t=task: f"{100 * r[f'{t}_control_hit_rate']:.1f}", lambda r, t=task: fmt_num(r[f'{t}_score_pooled']),
                lambda r, t=task: fmt_pct(r[f'{t}_clinvar_precision']), lambda r, t=task: fmt_num(r[f'{t}_clinvar_F1']),
                lambda r, t=task: fmt_p(r[f'{t}_clinvar_fisher_q'])]
    head = ['\\begingroup', '\\setlength{\\tabcolsep}{3pt}', '\\begin{tabular}{l|rrrrrrrr|rrrrrrrr}', '\\toprule',
            ' & \\multicolumn{8}{c|}{XGBoost} & \\multicolumn{8}{c}{PA} \\\\', '\\cmidrule(lr){2-9} \\cmidrule(lr){10-17}',
            'Setting & Hits & \\% & Gene-balanced [CI] & Ctrl \\% & AUROC & Prec. & $F_1$ & Fisher $p_\\text{BH}$ & Hits & \\% & '
            'Gene-balanced [CI] & Ctrl \\% & mAP$_\\text{norm}$ & Prec. & $F_1$ & Fisher $p_\\text{BH}$ \\\\', '\\midrule']
    body = _group_rows(frame, lambda r: ' & '.join([tex_escape(r.setting), *_cells(r, 'xgb', block('xgb')),
                                                    *_cells(r, 'pa', block('pa'))]) + ' \\\\', 17)
    return '\n'.join(head + body + ['\\end{tabular}', '\\endgroup']) + '\n'


# ----------------------------------------------------------------------------- generic small tables
def simple_tex(frame: pd.DataFrame, columns: list[tuple[str, str, object]], align: str | None = None) -> str:
    """columns: [(frame column, header, formatter)]; one row per frame row."""
    align = align or 'l' + 'r' * (len(columns) - 1)
    lines = ['\\begingroup', '\\setlength{\\tabcolsep}{3pt}', f'\\begin{{tabular}}{{{align}}}', '\\toprule',
             ' & '.join(h for _, h, _ in columns) + ' \\\\', '\\midrule']
    for _, r in frame.iterrows():
        lines.append(' & '.join(fn(r[c]) if fn else tex_escape(r[c]) for c, _, fn in columns) + ' \\\\')
    return '\n'.join(lines + ['\\bottomrule', '\\end{tabular}', '\\endgroup']) + '\n'
