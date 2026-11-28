"""Readers for the paper's source tables, shared by the key-number checker and the axis-correlation generator.

All paths point at stored outputs: the paper's generated tables (``figures/rebuttal_v2`` in the preprint clone, which
``rebuild_paper_assets.py`` verifies) and run folders under ``runs/``. Nothing here writes.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401

import csv
import json
import re
from functools import lru_cache
from pathlib import Path

WORK = (WORK + '')
import os
PAPER = Path(os.environ['MISLOCUS_PAPER'])  # the paper source (text) to check: env MISLOCUS_PAPER
from paths import FIG  # noqa: E402  the paper tables as built by paper/make_paper.py ($MISLOCUS_BUILD/figures/rebuttal_v2)
RUNS = WORK / 'runs'
# the paper's setting family: registry.EXCLUDED_NAMES (DINOv3 ViT-B since 2026-11-18) are left out of every reader here,
# also while a paper copy still carries their rows
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'items'))
from registry import EXCLUDED_NAMES  # noqa: E402


def rows(path: Path) -> list[dict]:
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def num(x):
    try:
        v = float(str(x).replace('$^{*}$', '').strip())
        return None if v != v else v
    except ValueError:
        return None


def hpa_rows():
    """{setting: {'mean_display', 'significant'}} from supp-hpa.tex (Table 5, tab:hpa_numbers; the csv lacks the #37 rows)."""
    out = {}
    for line in (FIG / 'supp-hpa.tex').read_text().split('\n'):
        if not line.rstrip().endswith('\\\\') or ' & ' not in line or line.startswith(('Setting', ' &', '\\')):
            continue
        c = [x.strip() for x in line.rstrip()[:-2].split(' & ')]
        m = re.match(r'([\d.]+) \[', c[1])
        if m:
            out[c[0].replace('\\&', '&')] = {'mean_display': m.group(1), 'significant': c[3]}
    return out


@lru_cache(None)
def clinvar_cells(task: str) -> dict[str, str]:
    """{setting: ClinVar cell as Table 1 printed it, e.g. '0.71$^{*}$'} from the ClinVar column of table2auc-{task}-all.tex."""
    out = {}
    for line in (FIG / f'table2auc-{task}-all.tex').read_text().split('\n'):
        if not line.rstrip().endswith('\\\\') or ' & ' not in line or line.startswith(('Setting', ' &', '\\')):
            continue
        c = [x.strip() for x in line.rstrip()[:-2].split(' & ')]
        if c[1] == 'n/m':
            out[c[0].replace('\\&', '&')] = 'n/m'
            continue
        q = pval(c[2]) if not c[2].startswith('$') else 0.0
        out[c[0].replace('\\&', '&')] = c[1] + ('$^{*}$' if q < 0.05 else '')
    return out


def _fill(r, task, au, ap, cv, sc, hits):
    r[f'{task}_auroc'] = num(au.split(' [')[0]) if au not in ('--', 'n/m') else None
    r[f'{task}_ap'] = num(ap)
    r[f'{task}_clinvar'] = num(cv)
    r[f'{task}_clinvar_sig'] = '$^{*}$' in cv
    r[f'{task}_score'] = num(sc.split(' [')[0]) if sc not in ('--', 'n/m') else None
    hm = re.match(r'(\d+) \(([\d.]+)\)', hits)
    r[f'{task}_hits'], r[f'{task}_ctrl'] = (int(hm.group(1)), float(hm.group(2))) if hm else (None, None)


@lru_cache(None)
def profile(name: str = 'table1-profile-all.tex') -> dict[str, dict]:
    """Parse a Table 1 profile .tex into {setting: fields}. Values keep the paper's rounding (strings and floats)."""
    out, group = {}, None
    for line in (FIG / name).read_text().split('\n'):
        m = re.search(r'\\textit\{([^}]*)\}', line)
        if m:
            group = 'adapted' if m.group(1).startswith('Adapted') else 'frozen' if m.group(1).startswith('Frozen') else 'baseline'
            continue
        if not line.rstrip().endswith('\\\\') or ' & ' not in line or line.startswith(('Setting', ' &')):
            continue
        c = [x.strip() for x in line.rstrip()[:-2].split(' & ')]
        r = {'setting': c[0].replace('\\&', '&'), 'group': group}
        if len(c) == 9:   # layout of 2026-11-17: HPA from supp-hpa (tab:hpa_numbers), ClinVar from the predictor tables (Tables 2 and 4)
            h = hpa_rows().get(r['setting'])
            r['hpa'], r['hpa_sig'] = (round(float(h['mean_display']), 3), int(h['significant'])) if h else (None, None)
            for task, off in (('xgb', 1), ('pa', 5)):
                au, ap, sc, hits = c[off:off + 4]
                cv = clinvar_cells(task).get(r['setting'], '--')
                _fill(r, task, au, ap, cv, sc, hits)
            if r['setting'] not in EXCLUDED_NAMES:
                out[r['setting']] = r
            continue
        hm = re.match(r'([\d.]+) \((\d+)\)', c[1])
        r['hpa'], r['hpa_sig'] = (float(hm.group(1)), int(hm.group(2))) if hm else (None, None)
        for task, off in (('xgb', 2), ('pa', 7)):
            au, ap, cv, sc, hits = c[off:off + 5]
            r[f'{task}_auroc'] = num(au.split(' [')[0]) if au not in ('--', 'n/m') else None
            r[f'{task}_ap'] = num(ap)
            r[f'{task}_clinvar'] = num(cv)
            r[f'{task}_clinvar_sig'] = '$^{*}$' in cv
            r[f'{task}_score'] = num(sc.split(' [')[0]) if sc not in ('--', 'n/m') else None
            hm = re.match(r'(\d+) \(([\d.]+)\)', hits)
            r[f'{task}_hits'], r[f'{task}_ctrl'] = (int(hm.group(1)), float(hm.group(2))) if hm else (None, None)
        if r['setting'] not in EXCLUDED_NAMES:
            out[r['setting']] = r
    return out


@lru_cache(None)
def table2(name: str) -> dict[str, dict]:
    """Parse table2-{xgb,pa}-{all,main}.tex: {setting: {predictor: (F1, p_BH, within_p_BH)}}."""
    preds = ['alphamissense', 'esm1b', 'revel', 'mutpred']
    out = {}
    for line in (FIG / name).read_text().split('\n'):
        if not line.rstrip().endswith('\\\\') or ' & ' not in line or line.startswith(('Setting', ' &', '\\')):
            continue
        c = [x.strip() for x in line.rstrip()[:-2].split(' & ')]
        if len(c) != 13:
            continue
        out[c[0].replace('\\&', '&')] = {p: (float(c[1 + 3 * i]), c[2 + 3 * i], c[3 + 3 * i]) for i, p in enumerate(preds)}
    return out


def pval(s: str) -> float:
    s = s.replace('$<$', '').strip()
    return float(s)


@lru_cache(None)
def csvmap(path: str, key: str = 'setting', **filters) -> dict:
    out = {}
    for r in rows(Path(path)):
        if all(r.get(k) == v for k, v in filters.items()):
            out[r[key]] = r
    return out


def image(prof: dict) -> list[str]:
    return [s for s, r in prof.items() if r['group'] in ('adapted', 'frozen') and s not in EXCLUDED_NAMES]


def baselines(prof: dict) -> list[str]:
    return [s for s, r in prof.items() if r['group'] == 'baseline']


LABELS = 'majority3'   # the paper's blinded labels: majority of three raters (user decision, 2026-11-16)


@lru_cache(None)
def heldout_profile(labels: str = LABELS) -> list[dict]:
    """heldout_profile.py output for a blinded-label set: majority3 (paper), intersection or all3 (robustness)."""
    # runs/issue-39/heldout-profile-<labels>: the regenerated profile with the channel-grid rows (written by the rebuild,
    # 2026-11-16); falls back to the #34 output
    new = RUNS / f'issue-39/heldout-profile-{labels}/heldout-profile.csv'
    return rows(new if new.is_file() else RUNS / f'issue-34-manual/heldout-profile-{labels}/heldout-profile.csv')


@lru_cache(None)
def blinded_labels(labels: str = LABELS):
    """{allele: 0/1} blinded labels on the held-out genes, built exactly as heldout_profile.py LABELS=<labels>."""
    import polars as pl
    # labels/blinded_majority.csv holds the majority-of-three labels (the paper's); the other label sets need the individual
    # rater answers, which are not released
    if labels != 'majority3':
        raise KeyError(f'blinded label set {labels!r} needs individual rater answers (not released)')
    t = pl.read_csv(Path(os.environ['MISLOCUS_DATA']) / 'labels/blinded_majority.csv').drop_nulls('mislocalized_majority3')
    return {a: int(y) for a, y in t.select('allele', 'mislocalized_majority3').iter_rows()}


@lru_cache(None)
def label_metrics_33() -> dict:
    out = {}
    for g in ('issue-33/comparison/all-genes', 'issue-37/comparison-mae/all-genes'):   # #33 ViT, #37 MAE channel-grid runs
        f = RUNS / g / 'label-metrics/label-metrics.csv'
        if f.is_file():
            out.update({(r['task'], r['representation']): r for r in rows(f) if r['cohort'] == 'any_available' and r['tier'] == 'L0_author'
                        and (g.startswith('issue-33') or r['representation'].endswith('_mae_s42'))})
    return out


def json_load(path: Path):
    return json.loads(Path(path).read_text())
