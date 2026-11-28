"""Spearman rank correlations between evaluation axes across the image settings of Table 1 (all) (issue #39; 19 before the #37 rows, 21 with them).

The letter's values come from the walk-through session's ``rebuttal/analyze_axis_correlations.py`` (canonical copy:
generators/analyze_axis_correlations.py). This script recomputes the same correlations, plus the hit-rate rows the
letter quotes, from stored outputs with full-precision values; it agrees with the canonical script to 2 decimals:
  * 17 settings from figures/rebuttal_v2/table1.csv (PA score floored at 0) and supp-hpa.csv;
  * fine-tuned 3ch/2ch SubCell ViT (#33) and MAE (#37) from runs/issue-33/comparison/all-genes/table/{table,hpa}.csv and
    runs/issue-37/comparison-mae/all-genes/table/{table,hpa}.csv, with the
    floored PA score taken from the paper's Table 1 (3 decimals; the #33 table holds the unfloored value);
  * blinded-label AUROC on the held-out genes, label set D.LABELS = majority3 (majority of three raters, 27/154
    positive; the paper's labels since 2026-11-16; intersection and all3 for robustness): the 17 #28 settings from
    runs/issue-34-manual/heldout-profile-<labels>/heldout-profile.csv, the two #33 rows computed from the #33 all-genes
    allele summaries (any_available, raw mean_score, PA unfloored) with the same labels.
    Canonical script for majority3: evidence/issue-34/tools/analyze_axis_correlations_majority3.py.
Axes per task: score (gene-balanced), hit rate, expert AUROC (L0), within-gene ClinVar AUROC, HPA mean mAP_norm, blinded AUROC.
ClinVar: all available variants (runs/issue-39/clinical-allvariants/within.csv, scripts/paper_build/clinical_allvariants.py) for
every setting; MISLOCUS_CLINICAL_COHORT=complete_pair_any gives the earlier complete-pair values (table1.csv / #33 tables).
Usage: python axis_correlations.py [--json out.json]
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
from scipy.stats import spearmanr

import paper_data as D

N33 = {'SC ft 3ch/ViT': 'fine-tuned 3ch ViT', 'SC ft 2ch/ViT': 'fine-tuned 2ch ViT',
       'SC ft 3ch/MAE': 'fine-tuned 3ch MAE', 'SC ft 2ch/MAE': 'fine-tuned 2ch MAE'}
R33 = {'SC ft 3ch/ViT': 'subcell_finetuned_rbg_vit_s42', 'SC ft 2ch/ViT': 'subcell_finetuned_bg_vit_s42',
       'SC ft 3ch/MAE': 'subcell_finetuned_rbg_mae_s42', 'SC ft 2ch/MAE': 'subcell_finetuned_bg_mae_s42'}
# all-genes report set of each fine-tuned channel-grid row: #33 (ViT) or #37 (MAE, evidence/issue-37/tools/compare_mae.sh)
G = {s: ('issue-37/comparison-mae/all-genes' if s.endswith('/MAE') else 'issue-33/comparison/all-genes') for s in N33}


def blinded_33(task, rep, labels=D.LABELS, g='issue-33/comparison/all-genes'):
    """Blinded-label AUROC of a #33 row with the same labels as heldout_profile.py LABELS=<labels>
    (default majority3), raw any_available mean_score (PA unfloored)."""
    import polars as pl
    from sklearn.metrics import roc_auc_score
    lab = D.blinded_labels(labels)
    human = pl.DataFrame({'allele': list(lab), 'human': list(lab.values())}, schema={'allele': pl.String, 'human': pl.Int8})
    s = pl.read_parquet(D.RUNS / f'{g}/{task}/allele_summary.parquet')
    s = s.filter((pl.col('cohort') == 'any_available') & (pl.col('representation') == rep)).select('allele', 'mean_score').drop_nulls('mean_score')
    h = s.join(human, on='allele')
    return float(roc_auc_score(h['human'].to_numpy(), h['mean_score'].to_numpy()))


COHORT = os.environ.get('MISLOCUS_CLINICAL_COHORT', 'any_available')
ALLV = {(r['task'], r['representation'], r['channel']): float(r['stratified_AUROC'])
        for r in csv.DictReader(open(D.RUNS / 'issue-39/clinical-allvariants/within.csv')) if r['predictor'] == 'clinvar'} if COHORT == 'any_available' else {}


def table(labels=D.LABELS):
    t1 = D.csvmap(str(D.FIG / 'table1.csv'))
    hpa = D.csvmap(str(D.FIG / 'supp-hpa.csv'))
    t33, h33 = {}, {}
    for g in sorted(set(G.values())):
        if (D.RUNS / g / 'table/table.csv').is_file():
            t33.update(D.csvmap(str(D.RUNS / g / 'table/table.csv')))
            h33.update(D.csvmap(str(D.RUNS / g / 'table/hpa.csv')))
    prof = D.profile()
    hum = {(r['task'], r['setting']): float(r['human_auc']) for r in D.heldout_profile(labels)
           if r['group'] in ('adapted', 'frozen') and r['human_auc'] not in ('', 'nan')}
    out = {}
    for s in D.image(prof):
        v = {}
        for t in ('xgb', 'pa'):
            if s in N33:
                r = t33[N33[s]]
                v[f'{t}_score'] = float(r[f'{t}_score_gene_macro']) if t == 'xgb' else prof[s]['pa_score']
                v[f'{t}_hits'] = float(r[f'{t}_hit_rate'])
                v[f'{t}_expert'] = float(r[f'{t}_L0_AUROC'])
                v[f'{t}_clinvar'] = float(r[f'{t}_clinvar_within_AUROC'])
            else:
                r = t1[s]
                v[f'{t}_score'] = float(r[f'{t}_score_gene_macro'])
                v[f'{t}_hits'] = float(r[f'{t}_hit_rate'])
                v[f'{t}_expert'] = float(r[f'{t}_L0_AUROC'])
                v[f'{t}_clinvar'] = float(r[f'{t}_clinvar_score_within_AUROC'])
            if ALLV:
                v[f'{t}_clinvar'] = ALLV[(t, R33[s], 'EMBED') if s in N33 else (t, t1[s]['representation'], t1[s]['channel'])]
            v[f'{t}_blinded'] = blinded_33(t, R33[s], labels, G[s]) if s in N33 else hum.get((t, s))
        v['hpa'] = float(h33[N33[s]]['mean_display']) if s in N33 else float(hpa[s]['mean_display'])
        out[s] = v
    return out


def rho(tab, a, b):
    keys = [s for s, v in tab.items() if v[a] is not None and v[b] is not None]
    return float(spearmanr([tab[s][a] for s in keys], [tab[s][b] for s in keys])[0]), len(keys)


def all_pairs(labels=D.LABELS):
    tab = table(labels)
    res = {}
    for t in ('xgb', 'pa'):
        for a in ('score', 'hits', 'hpa'):
            for b in ('expert', 'clinvar', 'blinded', 'hpa', 'score'):
                ka = 'hpa' if a == 'hpa' else f'{t}_{a}'
                kb = 'hpa' if b == 'hpa' else f'{t}_{b}'
                if ka != kb:
                    res[f'{t}:{a}~{b}'] = rho(tab, ka, kb)
    ranks = {}
    for k in ('hpa', 'pa_score', 'xgb_score'):
        order = sorted(tab, key=lambda s: -tab[s][k])
        ranks[k] = {s: order.index(s) + 1 for s in tab}
    return res, ranks, len(tab)


if __name__ == '__main__':
    res, ranks, n = all_pairs()
    for k, (r, m) in res.items():
        print(f'{k:24s} rho = {r:+.3f} (n = {m})')
    print('CellProfiler ALL ranks of', n, {k: v['CellProfiler ALL'] for k, v in ranks.items()})
    if '--json' in sys.argv:
        json.dump({'rho': res, 'ranks': ranks}, open(sys.argv[sys.argv.index('--json') + 1], 'w'), indent=1)
