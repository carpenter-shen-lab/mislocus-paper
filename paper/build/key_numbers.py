#!/usr/bin/env python3
"""Key-number map and checker for the revised MisLocus paper and the response letter (issue #39).

Every number quoted in the abstract, the main text (sections 1, 3, 4, 5), the main-text figure/table captions
(``sections/*.tex``) and ``rebuttal/RESPONSE_LETTER.md`` is covered by one claim below. A claim names the quoted text,
its source file and column, and the generator of that source. Claims of kind

  data      recompute the quoted text from the source and compare (a mismatch is reported);
  internal  must equal another quoted number or a table cell of the paper (consistency check);
  constant  a definition, threshold, design constant or literature value (only its presence is checked);
  manual    mapped to a source but not recomputed here (source named; checked by hand).

The checker reads the CURRENT paper files. It reports: mismatches, quotes no longer found (text changed), and numbers
in the text that no claim covers. It never edits the paper or the letter.

Usage: python key_numbers.py [--md evidence/repro/KEY_NUMBERS.md] [--paper DIR]
Exit status 1 if any data/internal claim mismatches or a quote is missing.
"""
from __future__ import annotations

# Table numbers in the notes and source strings below ("Table 4", "Table 7", ...) are the numbers at the time each claim was
# written; the appendix has been renumbered several times (last: 1af723b, the new A.1 tab:batch_counts is Table 3 and every
# later appendix table moved by +1). The \label in the same string, or the file name, identifies the table. No claim quote
# (the text checked against the paper) contains a literal appendix table number.

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_numbers as X  # noqa: E402
import paper_data as D  # noqa: E402

ABS, INT, DAT, RES, DIS = '0_abstract.tex', '1_introduction.tex', '3_dataset.tex', '4_results.tex', '5_discussion.tex'
LET = 'rebuttal/RESPONSE_LETTER.md'
T1PROF = 'figures/rebuttal_v2/table1-profile-{main,all}.tex (build_main_tables.py <- build_table1_profile.py <- #28 table1.csv; since the 2026-11-17 layout ClinVar is read from table2auc-{xgb,pa}-all.tex = Tables 2/4 and HPA from supp-hpa.csv = Table 5, paper_data.profile)'
G28 = 'scripts/rebuttal_l/build_paper_items.py (#28) + post-build patches (scripts/paper_build)'


@dataclass
class Claim:
    id: str
    file: str
    quote: str
    expect: Callable[[], str] | None
    source: str
    generator: str
    kind: str = 'data'
    note: str = ''
    result: str = field(default='', init=False)
    got: str = field(default='', init=False)


# ------------------------------------------------------------------ formatting helpers
def f(x, nd):
    s = f'{x:.{nd}f}'
    return s[1:] if s.startswith('-') and float(s) == 0 else s  # no "-0.00"


def rng(vals, nd, dash='--'):
    vals = [v for v in vals if v is not None]
    lo, hi = f(min(vals), nd), f(max(vals), nd)
    return lo if lo == hi else f'{lo}{dash}{hi}'


def irng(vals, dash='--'):
    vals = [int(round(v)) for v in vals if v is not None]
    return str(min(vals)) if min(vals) == max(vals) else f'{min(vals)}{dash}{max(vals)}'


def pc(x, nd=0):
    return f'{100 * x:.{nd}f}'


# ------------------------------------------------------------------ data
PM = lambda: D.profile('table1-profile-main.tex')  # noqa: E731  (main Table 1 shows a subset; claims use all settings, PA_())
PA_ = lambda: D.profile('table1-profile-all.tex')  # noqa: E731
T1 = lambda: D.csvmap(str(D.FIG / 'table1.csv'))  # noqa: E731
HPA = lambda: D.csvmap(str(D.FIG / 'supp-hpa.csv'))  # noqa: E731


def lac(task):
    return {r['setting']: r for r in D.rows(D.FIG / 'supp-lacoste.csv') if r['task'] == task}


def img(p):
    return D.image(p)


def col(p, settings, key):
    return [p[s][key] for s in settings]


def l33(task, rep):
    return D.label_metrics_33()[(task, rep)]


R33 = {'SC ft 3ch/ViT': 'subcell_finetuned_rbg_vit_s42', 'SC ft 2ch/ViT': 'subcell_finetuned_bg_vit_s42',
       'SC ft 3ch/MAE': 'subcell_finetuned_rbg_mae_s42', 'SC ft 2ch/MAE': 'subcell_finetuned_bg_mae_s42'}   # #33 ViT, #37 MAE


def expert_field(task, s, field_):
    """Expert-label metric for any image setting (17 from supp-lacoste.csv, #33 rows from their label metrics)."""
    if s in R33:
        r = l33(task, R33[s])
        return float({'called': r['TP'], 'FP': r['FP'], 'precision': r['precision'], 'recall': r['recall']}[field_])
    r = lac(task)[s]
    return float({'called': r['TP'], 'FP': r['FP'], 'precision': r['precision'], 'recall': r['recall']}[field_])


def ho(task, groups=('adapted', 'frozen'), exclude=('CellProfiler ALL', 'CellProfiler GFP'), settings=None, labels=D.LABELS):
    """Held-out-profile rows. Learned settings = the released models, adapted + frozen, no CellProfiler (user decision 2026-11-18,
    via -26: the blinded-label ranges of the text are defined over the released models; the retrained rows of Table 14, now with
    the seed-43 Cytoself, are compared in A.5.3 / A.5.8 instead). Until 2026-11-18 the default also included 'retrained'."""
    out = []
    for r in D.heldout_profile(labels):
        if r['task'] != task or r['group'] not in groups:
            continue
        if settings is not None and r['setting'] not in settings:
            continue
        if settings is None and r['setting'] in exclude:
            continue
        out.append(r)
    return out


def t2mean(name, s):
    t = D.table2(name)[s]
    return sum(v[0] for v in t.values()) / 4


def tax(task, settings):
    rows = [r for r in D.rows(D.RUNS / f'issue-35/taxonomy/final-{task}/taxonomy-{task}.csv') if r['set'] == 'labelled' and r['name'] in settings]
    hits = sum(int(r['hits']) for r in rows)
    s = lambda k: sum(int(r[k]) if r[k] not in ('', '-') else 0 for r in rows)  # noqa: E731
    return {k: s(k) / hits for k in ('C1', 'C2', 'C3', 'C4', 'C5')} | {
        'rest': (s('cell_loss') + s('unscored')) / hits, 'noise': sum(float(r['C6_expected_in']) for r in rows) / hits}


LEARNED7 = ['SubCell FT-ViT (4ch)', 'SubCell FT-MAE (4ch)', 'SubCell frozen RBG-ViT (3ch)', 'SubCell frozen RBG-MAE (3ch)',
            'MorphEM-GFP', 'MorphEM-ALL', 'Cytoself']


def second_rater(pattern, group=1):
    t = (D.RUNS / 'issue-34-manual/colleague/results/second-rater.md').read_text()
    return re.search(pattern, t).group(group)


def s36(task, a, b, key):
    for p in D.json_load(D.RUNS / 'issue-36/analysis/summary.json')['pairs']:
        if p['task'] == task and p['a'] == a and p['b'] == b:
            return p[key]
    raise KeyError((task, a, b))


def sub_rev():
    return {(r['task'], r['setting']): r for r in D.rows(D.RUNS / 'issue-38/submitted-vs-revised.csv')}


HS = 'runs/issue-3/harmonized/heldout-table1-standard-clipPA.csv (task xgb, subset held-out genes; copy in evidence/issue-3/harmonized)'
HSG = 'evidence/issue-3/harmonized/heldout_table1_standard.py (#3, Table 1 standard)'


def hs(family, model, subset='held-out genes', key='score', task='xgb'):
    for r in D.rows(D.RUNS / 'issue-3/harmonized/heldout-table1-standard-clipPA.csv'):
        if r['task'] == task and r['family'] == family and r['model'] == model and r['subset'] == subset:
            return float(r[key])
    raise KeyError((family, model, subset))


def sgn(x, nd=3):
    v = f'{x:+.{nd}f}'
    return v.replace('-', '−')


def hdiff(family, model):
    return f"{sgn(hs(family, model))} [{sgn(hs(family, model, key='lo')).lstrip('+')}, {sgn(hs(family, model, key='hi')).lstrip('+')}]"


_CORR = None


def corr(key):
    global _CORR
    if _CORR is None:
        import axis_correlations as A
        _CORR = A.all_pairs()
    return _CORR[0][key][0]


def corr_rank(axis, s='CellProfiler ALL'):
    corr('xgb:score~hpa')
    return _CORR[1][axis][s]


def corr_n():
    corr('xgb:score~hpa')
    return _CORR[2]


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


# ------------------------------------------------------------------ claims
C = []


def claim(id_, file, quote, expect=None, source='', generator='', kind='data', note=''):
    C.append(Claim(id_, file, quote, expect, source, generator, kind if expect is not None or kind != 'data' else 'manual', note))


# ---- dataset and design constants (submitted text, unchanged)
INV = 'sections/allele_inventory_table.tex (submitted, unchanged; released crop manifest, HF anonymous-xyz96/MisLocus@74f63113)'


def inv(row, col_=1):
    t = (D.PAPER / 'sections/allele_inventory_table.tex').read_text()
    line = next(l for l in t.split('\n') if l.strip().startswith(row))
    return [c.strip().rstrip('\\').strip() for c in line.split('&')][col_]


claim('abs-cells', ABS, '3.3 million', lambda: '3.3 million', 'released crop manifest: 3,332,309 QC-passed cells (§3)', 'submitted text', 'constant')
claim('abs-ref', ABS, '250 reference proteins and 1,291 variants', lambda: f"{inv('Reference proteins', 2)} reference proteins and {inv('Variant proteins', 2)} variants", INV, 'submitted', 'internal')
claim('abs-19', ABS, 'We evaluate 19 image representations', lambda: f'We evaluate {len(img(PA_()))} image representations', 'image settings in Table 1 (all) = adapted + frozen rows', T1PROF)
# ---- qualitative statements of the abstract (ab0aa41), checked against Table 1 (all 21 image settings). The expected text
# equals the quote when the stated pattern holds; otherwise it names what fails ("NOT SUPPORTED: ...").
def _rngs(task, key, settings=None):
    v = [PA_()[s][f'{task}_{key}'] for s in (settings or img(PA_())) if PA_()[s].get(f'{task}_{key}') is not None]
    return min(v), max(v)


def _abs_similar():
    q = 'all image representations achieve similar agreement with expert visual mislocalization annotations and clinical variant classifications'
    xe, xc, pe, pc = _rngs('xgb', 'auroc'), _rngs('xgb', 'clinvar'), _rngs('pa', 'auroc'), _rngs('pa', 'clinvar')
    ok = (xe[1] - xe[0]) < (pe[1] - pe[0]) and (xc[1] - xc[0]) < (pc[1] - pc[0]) and xe[0] >= 0.8
    return q if ok else f'NOT SUPPORTED: XGB expert {xe}, ClinVar {xc} vs PA expert {pe}, ClinVar {pc}'


def _abs_pa_best():
    q = 'a SubCell model fine-tuned on MisLocus best aligns with expert and clinical labels and best organizes proteins by subcellular localization'
    P, im = PA_(), img(PA_())
    tops = {k: max(im, key=lambda s: (P[s][k] if P[s][k] is not None else -1)) for k in ('pa_auroc', 'pa_clinvar', 'hpa')}
    ties = {k: [s for s in im if P[s][k] == P[tops[k]][k]] for k in tops}
    bl = {r['setting']: float(r['human_auc']) for r in ho('pa', ('adapted', 'frozen'), exclude=())}
    tops['pa_blinded'] = max(bl, key=bl.get)
    ok = all(s.startswith('SC ft') for k in ties for s in ties[k])   # expert (Lacoste) and ClinVar labels, HPA; blinded labels reported in the note
    return q if ok else f'NOT SUPPORTED: PA tops {tops}, ties {ties}'


def _abs_context():
    q = 'simple baselines such as non-protein stain intensity can yield mislocalization hit rates similar to learned representations yet agree with these labels only at chance'
    P, im, c = PA_(), img(PA_()), PA_()['Intensity context']
    hx, hp_ = [P[s]['xgb_hits'] for s in im], [P[s]['pa_hits'] for s in im]
    bl = [float(r['human_auc']) for t in ('xgb', 'pa') for r in ho(t, ('baseline',), exclude=(), settings=('Morphology-only', 'Intensity context'))]
    ok = (min(hx) <= c['xgb_hits'] <= max(hx) and min(hp_) <= c['pa_hits'] <= max(hp_)
          and all(v <= 0.55 for v in (c['xgb_auroc'], c['pa_auroc'], c['xgb_clinvar'], c['pa_clinvar'])) and not c['xgb_clinvar_sig'] and all(v <= 0.6 for v in bl))
    return q if ok else (f"NOT SUPPORTED: context hits {c['xgb_hits']}/{c['pa_hits']} vs learned {min(hx)}-{max(hx)}/{min(hp_)}-{max(hp_)}, expert {c['xgb_auroc']}/{c['pa_auroc']}, "
                         f"ClinVar {c['xgb_clinvar']}/{c['pa_clinvar']}, blinded {bl}")


claim('abs-xgb-similar', ABS, 'all image representations achieve similar agreement with expert visual mislocalization annotations and clinical variant classifications',
      _abs_similar, 'Table 1 (all) XGB expert AUROC 0.83-0.92 and Table 4 within-gene ClinVar 0.64-0.75 across the 21 image settings, narrower than PA (0.72-0.88, 0.52-0.69)', T1PROF,
      note='"Similar" read as: XGB ranges narrower than PA ranges and every image setting at expert AUROC >= 0.80. CIs overlap widely; Cytoself has a lower expert AP (0.38 vs 0.55-0.73).')
claim('abs-pa-best', ABS, 'a SubCell model fine-tuned on MisLocus best aligns with expert and clinical labels and best organizes proteins by subcellular localization',
      _abs_pa_best, 'Table 1 (all) PA expert AUROC, Table 4 PA within-gene ClinVar AUROC, Table 5 (tab:hpa_numbers) HPA; held-out profile PA blinded AUROC (majority3)', T1PROF,
      note='Point estimates only: SC ft/ViT tops PA expert AUROC (0.88), PA within-gene ClinVar (0.689; SC ft 3ch/MAE 0.686, both print as 0.69) and HPA (0.079); CIs overlap other settings. Against the blinded majority labels SC ft/ViT is not first under PA (0.935; MorphEM GFP 0.946, SC frozen 3ch/ViT 0.945).')
# abs-context-chance retired: the abstract sentence on non-protein stain intensity was commented out at 522d08d (co-author 35678b0)
claim('int-lacoste', INT, 'profiled $3,448$ genetic variants across $1,269$ proteins and reported mislocalization in 16% of pathogenic', None, 'Lacoste et al. 2024 (literature)', '-', 'constant')
claim('int-cells', INT, '3,332,309 high-quality single-cell images', None, 'released crop manifest (HF anonymous-xyz96/MisLocus@74f63113)', 'submitted text', 'constant')
claim('int-bio', INT, 'including 3,002,837 images from the biological cohort of 250 reference proteins and 1,291 protein variants', None, 'released crop manifest; allele inventory', 'submitted text', 'constant')
claim('int-19', INT, 'we benchmark 19 feature sets', lambda: f'we benchmark {len(img(PA_()))} feature sets', 'image settings in Table 1 (all)', T1PROF)
claim('dat-384', DAT, '384-well plates', None, 'assay design', '-', 'constant')
claim('dat-cells', DAT, 'The full manifest contains 3,332,309 QC-passed cells', None, 'released crop manifest', 'submitted text', 'constant')
claim('dat-design', DAT, 'covers 1,623 tested proteins (excluding proteins used as experimental controls), including 281 reference proteins and 1,342 variants, across 310 genes',
      lambda: f"covers {inv('Tested proteins', 1)} tested proteins (excluding proteins used as experimental controls), including {inv('Reference proteins', 1)} reference proteins and {inv('Variant proteins', 1)} variants, across {inv('Unique genes', 1)} genes", INV, 'submitted', 'internal')
claim('dat-released', DAT, 'retains 1,541 tested proteins, including 250 reference proteins and 1,291 variants, across 282 genes',
      lambda: f"retains {inv('Tested proteins', 2)} tested proteins, including {inv('Reference proteins', 2)} reference proteins and {inv('Variant proteins', 2)} variants, across {inv('Unique genes', 2)} genes", INV, 'submitted', 'internal')
claim('dat-pairs', DAT, 'Of these, 125 reference proteins retain at least one variant, yielding 1,055 reference-variant pairs',
      lambda: f"Of these, {inv('Paired reference proteins', 2)} reference proteins retain at least one variant, yielding {inv('Paired variant proteins', 2)} reference-variant pairs", INV, 'submitted', 'internal')
def _heldout_n():
    r = D.json_load(D.RUNS / 'issue-3/comparison-v2-final/report.json')
    n = {(t, c): r['tasks'][t][c]['held_out'] for t in ('xgb', 'pa') for c in ('any_available',)}
    genes = {len(r['held_out_genes'])} | {h['n_genes'] for h in n.values()}
    alleles = {h['n_alleles'] for h in n.values()}
    assert len(genes) == 1 and len(alleles) == 1, (genes, alleles)   # same 24 genes / 162 variants under XGB and PA
    return genes.pop(), alleles.pop()


claim('dat-24', DAT, 'by retraining these models with all cells of 24 genes (162 variants) withheld',
      lambda: f"by retraining these models with all cells of {_heldout_n()[0]} genes ({_heldout_n()[1]} variants) withheld",
      'runs/issue-3/comparison-v2-final/report.json held_out_genes and tasks.{xgb,pa}.any_available.held_out (n_genes, n_alleles; complete pairs 156 XGB / 158 PA)',
      'scripts/rebuttal_a split (#3)', note='Sentence from the 3_dataset merge (co-author / -49). The retrained models are fine-tuned SubCell ViT and MAE and Cytoself (Tab. rebuttal_heldout_t1).')
claim('dat-axes', DAT, '{(1) reference--variant mislocalization detection}', None, 'section numbering', '-', 'constant')
claim('dat-axes2', DAT, '{(2) clinical agreement}', None, 'section numbering', '-', 'constant')
claim('dat-axes3', DAT, '{(3) reference-localization structure}', None, 'section numbering', '-', 'constant')
claim('dat-expert', '6-3_evaluation_supp.tex', 'expert mislocalization calls for the 64 variants also visually annotated by (9 mislocalized',
      lambda: f"expert mislocalization calls for the {lac('xgb')['SC ft/ViT']['n']} variants also visually annotated by ({lac('xgb')['SC ft/ViT']['n_pos']} mislocalized",
      'figures/rebuttal_v2/supp-lacoste.csv n, n_pos', G28)
claim('dat-24b', '6-3_evaluation_supp.tex', 'blinded visual mislocalization labels on 24 held-out genes', lambda: f"blinded visual mislocalization labels on {len(D.json_load(D.RUNS / 'issue-3/comparison-v2-final/report.json')['held_out_genes'])} held-out genes", 'runs/issue-3/comparison-v2-final/report.json', '#3')
claim('dat-1055', DAT, 'The inventory contains 1,055 potential', lambda: f"The inventory contains {inv('Paired variant proteins', 2)} potential", INV, 'submitted', 'internal')
claim('dat-n', DAT, '980 for supervised XGBoost and 993 for unsupervised retrieval',
      lambda: f"{int(float(T1()['SC ft/ViT']['xgb_n']))} for supervised XGBoost and {int(float(T1()['SC ft/ViT']['pa_n']))} for unsupervised retrieval",
      'figures/rebuttal_v2/table1.csv xgb_n, pa_n (any_available cohort)', G28)
claim('dat-norm', DAT, 'where 0 corresponds to the random-retrieval baseline and 1 to perfect separation', None, 'definition of mAP_norm', '-', 'constant')
# ---- §4.1 expert, blinded, scores
claim('res-expert-n', RES, 'expert mislocalization calls from across the 64 overlapping variants (9 mislocalized, 55 unchanged)',
      lambda: f"expert mislocalization calls from across the {lac('xgb')['SC ft/ViT']['n']} overlapping variants ({lac('xgb')['SC ft/ViT']['n_pos']} mislocalized, {lac('xgb')['SC ft/ViT']['n_neg']} unchanged)", 'supp-lacoste.csv n, n_pos', G28)
def _v1v2_called():
    """Sidak "Called" (second number) of tab:rebuttal_v1_v2 (supp-submitted-revised.tex) per setting."""
    out = {}
    for l in (D.PAPER / 'figures/rebuttal_v2/supp-submitted-revised.tex').read_text().split('\n'):
        c = [x.strip() for x in l.rstrip().rstrip('\\').split(' & ')]
        if len(c) == 11 and '/' in c[7] and not l.startswith('Setting'):
            out[c[0]] = int(c[7].split('/')[1])
    return out


def _called_every():
    v = _v1v2_called()
    bad = [s for s in img(PA_()) if s in v and v[s] != expert_field('xgb', s, 'called')]
    missing = [s for s in img(PA_()) if s not in v]
    if bad or missing:
        return f'NOT SUPPORTED: v1_v2 Called differs for {bad}, missing {missing}'
    return f"detects {irng([v[s] for s in img(PA_())])} of the 9 mislocalized variants"


claim('res-expert-called', RES, 'detects 8--9 of the 9 mislocalized variants', _called_every,
      'tab:rebuttal_v1_v2 (supp-submitted-revised.tex) Called, Sidak, all 21 image settings; equals supp-lacoste.csv TP + #33/#37 label metrics (asserted)',
      'build_table_38.py; ' + G28, note='Points at tab:rebuttal_v1_v2 since Table 9 (tab:rebuttal_lacoste) left the paper (main-expand, 2026-11-18).')
claim('res-expert-auroc', RES, 'clearly separates them from unchanged variants (AUROC 0.83--0.92', lambda: f"clearly separates them from unchanged variants (AUROC {rng(col(PA_(), img(PA_()), 'xgb_auroc'), 2)}", 'Table 1 (main) Expert AUROC, XGB, image rows', T1PROF)
claim('res-expert-ap', RES, 'average precision 0.38--0.73',
      lambda: f"average precision {rng(col(PA_(), img(PA_()), 'xgb_ap'), 2)}", 'Table 1 (main) Expert AP, XGB; chance = 9/64', T1PROF)
claim('res-cellcount', RES, 'the cell-count baseline fails to separate them (AUROC 0.51)',
      lambda: f"the cell-count baseline fails to separate them (AUROC {f(PA_()['Cell count (site)']['xgb_auroc'], 2)})", 'Table 1 (main) Expert AUROC, Cell count (site)', T1PROF,
      kind='pending', note='main-expand: Table 1 keeps only the site-level cell count; the well-level 0.48 was only in Table 9 (retired).')
MAIN_IMG = lambda: [s for s in img(PA_()) if not s.startswith('DINOv3 ViT-B')]   # image rows of the 23-row main Table 1  # noqa: E731
claim('res-precision', RES, 'Hit-call precision against these manual calls is modest (0.22--0.33 under XGBoost',
      lambda: f"Hit-call precision against these manual calls is modest ({rng([expert_field('xgb', s, 'precision') for s in MAIN_IMG()], 2)} under XGBoost",
      'Table 1 (main) Prec., XGB, the 19 image rows (= supp-lacoste.csv precision + #33/#37 label metrics; same range over all 21)', G28 + '; layout_tables.py',
      kind='pending', note='main-expand: "16--30 of the 55" (negatives called) left with Table 9 (retired).')
claim('res-24', RES, 'scored paired reference and variant images for all 162 variants across 24 held-out genes', None, 'holdout_genes_v1.json; three raters (#34)', '#3, #34', 'constant')
claim('res-blinded', RES, 'AUROC 0.91--0.94 under XGBoost and 0.88--0.95 under PA), whereas the all-channel and non-protein intensity baselines remain near chance (0.37--0.56',
      lambda: f"AUROC {rng([float(r['human_auc']) for r in ho('xgb')], 2)} under XGBoost and {rng([float(r['human_auc']) for r in ho('pa')], 2)} under PA), whereas the all-channel and non-protein intensity baselines remain near chance ({rng([float(r['human_auc']) for t in ('xgb', 'pa') for r in ho(t, ('baseline',), settings=('Intensity ALL', 'Morphology-only'))], 2)}",
      'runs/issue-34-manual/heldout-profile-majority3/heldout-profile.csv human_auc (learned = released models, adapted+frozen without CellProfiler; baselines = Intensity ALL + context)',
      'scripts/paper_build/generators/heldout_profile.py LABELS=majority3',
      note='Released models only (adapted + frozen, no CellProfiler; user decision 2026-11-18 via -26): the retrained rows of Table 14 are not in the range (retrained seed-43 Cytoself PA 0.829 would extend the PA range to 0.83).')
claim('res-gb', RES, 'four-channel fine-tuned SubCell achieves the highest gene-balanced AUROC (0.808 for ViT and 0.799 for MAE), followed closely by CellProfiler-GFP (0.785',
      lambda: (f"four-channel fine-tuned SubCell achieves the highest gene-balanced AUROC ({f(PA_()['SC ft/ViT']['xgb_score'], 3)} for ViT and {f(PA_()['SC ft/MAE']['xgb_score'], 3)} for MAE), "
               f"followed closely by CellProfiler-GFP ({f(PA_()['CellProfiler GFP']['xgb_score'], 3)}")
      if sorted(img(PA_()), key=lambda s: -PA_()[s]['xgb_score'])[:3] == ['SC ft/ViT', 'SC ft/MAE', 'CellProfiler GFP'] else 'ORDER CHANGED: ' + ', '.join(sorted(img(PA_()), key=lambda s: -PA_()[s]['xgb_score'])[:3]),
      'Table 1 Score (XGB gene-balanced AUROC) and its ordering', T1PROF)
claim('res-cyto', RES, 'Cytoself produces the highest hit rate (43.1%) despite having the lowest mean AUROC among image representations (0.695), and simple intensity-only baselines still flag 23--27%',
      lambda: (f"Cytoself produces the highest hit rate ({pc(float(T1()['Cytoself']['xgb_hit_rate']), 1)}%) despite having the lowest mean AUROC among image representations ({f(PA_()['Cytoself']['xgb_score'], 3)}), "
               f"and simple intensity-only baselines still flag {irng([100 * float(T1()[s]['xgb_hit_rate']) for s in ('Intensity GFP', 'Intensity ALL', 'Morphology-only')])}%")
      if max(img(PA_()), key=lambda s: float(T1()[s]['xgb_hit_rate']) if s in T1() else PA_()[s]['xgb_hits'] / 100) == 'Cytoself' and min(img(PA_()), key=lambda s: PA_()[s]['xgb_score']) == 'Cytoself' else 'RANK CHANGED',
      'table1.csv xgb_hit_rate; Table 1 Score', G28)
FT24 = ('SC ft/ViT', 'SC ft/MAE', 'SC ft 2ch/ViT', 'SC ft 2ch/MAE')   # two- and four-channel fine-tuned SubCell (ViT and MAE)
claim('res-pa-ft', RES, 'Two- and four-channel fine-tuned SubCell models achieve the highest gene-balanced {mAP\\_norm} (0.394--0.402',
      lambda: f"Two- and four-channel fine-tuned SubCell models achieve {'the highest' if set(sorted(img(PA_()), key=lambda s: -PA_()[s]['pa_score'])[:len(FT24)]) == set(FT24) else 'NOT THE HIGHEST'} gene-balanced {{mAP\\_norm}} ({rng([PA_()[s]['pa_score'] for s in FT24], 3)}",
      'Table 1 PA Score (floored), fine-tuned SubCell 2ch/4ch ViT and MAE', T1PROF)
claim('res-pa-hits', RES, 'with unsupervised hit rates of 27--34% across SubCell configurations',
      lambda: f"with unsupervised hit rates of {irng([PA_()[s]['pa_hits'] for s in img(PA_()) if s.startswith('SC ')])}% across SubCell configurations",
      'Table 1 PA Score (floored) and PA Hits, SubCell rows', T1PROF)
claim('res-pa-other', RES, 'Protein-channel MorphEM (0.359) and DINOv3 ViT-S (0.357) remain competitive, whereas Cytoself drops to 0.199 and CellProfiler performs poorly (0.076--0.106, with only 3--4% hits)',
      lambda: (f"Protein-channel MorphEM ({f(PA_()['MorphEM GFP']['pa_score'], 3)}) and DINOv3 ViT-S ({f(PA_()['DINOv3 ViT-S GFP']['pa_score'], 3)}) remain competitive, whereas Cytoself drops to {f(PA_()['Cytoself']['pa_score'], 3)} "
               f"and CellProfiler performs poorly ({rng([PA_()[s]['pa_score'] for s in ('CellProfiler ALL', 'CellProfiler GFP')], 3)}, with only {irng([PA_()[s]['pa_hits'] for s in ('CellProfiler ALL', 'CellProfiler GFP')])}% hits)"),
      'Table 1 PA Score and Hits (DINOv3-GFP = ViT-S, as the Results text; ViT-B GFP 0.356 is appendix-only)', T1PROF)
# res-intall retired at 27ea186: the all-channel-intensity sentence left 4_results in co-author's rewrite (ed14c7e)


def topk(setting, k, colname):
    for r in D.rows(D.RUNS / 'issue-7/topk/out/topk-summary.csv'):
        if r['setting'] == setting and int(r['K']) == k:
            return float(r[colname])


claim('res-clinvar', RES, 'within-gene ClinVar AUROC 0.67--0.76', lambda: f"within-gene ClinVar AUROC {rng(col(PA_(), img(PA_()), 'xgb_clinvar'), 2)}", 'Table 2 / Table 4 ClinVar column, XGB, image rows', T1PROF)
NUMW = {0: 'zero', 1: 'one', 2: 'two', 3: 'three', 4: 'four'}
ALLV = D.RUNS / 'issue-39/clinical-allvariants'   # clinical statistics on all available variants (scripts/paper_build/clinical_allvariants.py)


def allv_within(task, predictor='clinvar'):
    """{(representation, channel): row} of the all-variant within-gene statistics (coarse labels)."""
    return {(r['representation'], r['channel']): r for r in D.rows(ALLV / 'within.csv')
            if r['task'] == task and r['predictor'] == predictor and r['tier'] == 'coarse'}


def _qbh_max():
    """Largest BH q (pair-weighted, main family, XGB, ClinVar) over the image settings: the p_BH printed in Tables 2 and 7."""
    import registry as _R
    base = ('intensity_only', 'cell_count', 'cell_count_abundance')
    return max(float(r['q_w']) for r in D.rows(D.RUNS / 'issue-39/clinical-align/clinvar-wg.csv')
               if r['family'] == 'main' and r['cohort'] == 'any_available' and r['task'] == 'xgb' and r['predictor'] == 'clinvar'
               and r['representation'] not in base and not _R.excluded(r['representation'], r['channel']))


def strat_p_max():
    image_reps = {(r['representation'], r['channel']) for r in T1().values() if r['group'] != 'baseline'}
    w = allv_within('xgb')
    return max(float(r['stratified_AUROC_perm_p']) for k, r in w.items() if k in image_reps or k[0].endswith('_s42'))


def strat_p_max_complete_pairs():
    image_reps = {(r['representation'], r['channel']) for r in T1().values() if r['group'] != 'baseline'}
    vals = [float(r['stratified_AUROC_perm_p']) for r in D.rows(D.RUNS / 'issue-28/reports/main/gene-balanced/clinical-within-gene.csv')
            if r['task'] == 'xgb' and r['predictor'] == 'clinvar' and r['tier'] == 'coarse' and r['cohort'] == 'ANY_complete_pair'
            and (r['representation'], r['channel']) in image_reps]
    vals += [float(r['stratified_AUROC_perm_p']) for r in D.rows(D.RUNS / 'issue-33/comparison/all-genes/gene-balanced/clinical-within-gene.csv')
             if r['task'] == 'xgb' and r['predictor'] == 'clinvar' and r['tier'] == 'coarse' and r['cohort'] == 'ANY_complete_pair'
             and r['representation'].endswith('_s42')]
    return max(vals)


def cp_shift():
    """Within-gene ClinVar AUROC, all available variants minus complete pairs, over every setting and both tasks."""
    out = []
    for task in ('xgb', 'pa'):
        cp = {(r['representation'], r['channel']): float(r['stratified_AUROC']) for path in (
            D.RUNS / 'issue-28/reports/main/gene-balanced/clinical-within-gene.csv', D.RUNS / 'issue-33/comparison/all-genes/gene-balanced/clinical-within-gene.csv',
            D.RUNS / 'issue-37/comparison-mae/all-genes/gene-balanced/clinical-within-gene.csv') for r in D.rows(path)
            if r['task'] == task and r['predictor'] == 'clinvar' and r['tier'] == 'coarse' and r['cohort'] == 'ANY_complete_pair' and r['stratified_AUROC']}
        out += [float(r['stratified_AUROC']) - cp[k] for k, r in allv_within(task).items() if k in cp and not (task == 'pa' and k == ('intensity_only', 'GFP'))]   # PA Intensity GFP: n/m in the paper
    return min(out), max(out)



claim('res-clinvar-p', RES, X.clean_tex(r'$p_\text{BH} \le 0.003$'), lambda: X.clean_tex(f"$p_\\text{{BH}} \\le {math.ceil(_qbh_max() * 1000 - 1e-9) / 1000:.3f}$"),
      'runs/issue-39/clinical-allvariants/within.csv stratified_AUROC_perm_p (XGB, ClinVar coarse, all available variants; max over the 19 image settings (2026-11-18: DINOv3 ViT-B out of the paper, registry.EXCLUDED_SETTINGS))', 'scripts/paper_build/clinical_allvariants.py',
      note='Quote reads "p <= 0.008" in the PDF (the <= symbol is a LaTeX macro).')
T2CSV = Path(__file__).resolve().parents[1] / 'reference/evidence/repro/table2auc.csv'   # all-variant build output (= runs/issue-39/figures-rebuttal_v2-allvariants)
T2A = 'evidence/repro/table2auc.csv (all-variant companion of table2auc-*.tex; the paper copy of table2auc.csv still holds the complete-pair values): within-gene AUROC vs binarized predictor labels, BH across settings'
T2G = 'build_main_tables.py (Table 2 score-based part) <- reports/main + #33 gene-balanced clinical-within-gene.csv'


def t2a(task, s):
    rs = [r for r in D.rows(T2CSV) if r['task'] == task and r['setting'] == s]
    return sum(float(r['within_gene_AUROC']) for r in rs) / len(rs), sum(float(r['q_BH']) < 0.05 for r in rs)


def t2set(task, group):
    """Settings of a group over ALL settings (Table 1 all); a setting without Table 2 values is an error, not skipped
    (a silent filter here let the 21-setting update go unchecked)."""
    main = PA_()
    out = [s for s in main if main[s]['group'] == group or (group == 'image' and main[s]['group'] in ('adapted', 'frozen'))]
    if task == 'pa':
        out = [s for s in out if s != 'Intensity GFP' and not s.startswith('Cell count')]   # n/m, not scored under PA
    have = {r['setting'] for r in D.rows(T2CSV) if r['task'] == task}
    missing = [s for s in out if s not in have]
    assert not missing, ('table2auc.csv lacks', task, missing)
    return out


claim('res-t2-all', RES, '(mean within-gene AUROC 0.68--0.74 over all settings, all $p_ {BH}<0.05$',
      lambda: (f"(mean within-gene AUROC {rng([t2a('xgb', s)[0] for s in t2set('xgb', 'image')], 2)} over all settings, "
               + ("all $p_ {BH}<0.05$" if all(t2a('xgb', s)[1] == 4 for s in t2set('xgb', 'image')) else
                  'NOT ALL SIGNIFICANT: ' + ', '.join(f"{s} {t2a('xgb', s)[1]}/4" for s in t2set('xgb', 'image') if t2a('xgb', s)[1] < 4))),
      T2A + '; all 21 image settings, BH q < 0.05 for all four predictors in every setting', T2G)
claim('res-t2-base', RES, 'whereas the intensity and cell-count baselines remain near chance (0.51--0.61)',
      lambda: f"whereas the intensity and cell-count baselines remain near chance ({rng([t2a('xgb', s)[0] for s in t2set('xgb', 'baseline')], 2)})",
      T2A + '; trivial baselines', T2G)


def _twice():
    x, p = boot_spread(0), boot_spread(1)
    raw = [float(boot_spread_raw(i)[0]) for i in (0, 1)]
    r = raw[1] / raw[0]
    return 'twice the XGBoost spread' if 1.75 <= r <= 2.25 else f'RATIO {r:.2f} (PA {raw[1]:.3f} / XGB {raw[0]:.3f})'


claim('res-twice', RES, 'twice the XGBoost spread', _twice, 'figures/rebuttal_v2/predictor-auroc-boot.tex: best minus worst mean predictor AUROC over the image settings, PA 0.136 / XGB 0.071 = 1.9',
      'build_predictor_bootstrap.py', note='Point estimates; the spread CIs overlap (XGB 0.053-0.112, PA 0.064-0.215).')
claim('res-cp-pa-clinvar', RES, 'they barely separate under unsupervised retrieval (AUROC 0.53--0.59',
      lambda: f"they barely separate under unsupervised retrieval (AUROC {rng([PA_()[s]['pa_clinvar'] for s in ('CellProfiler ALL', 'CellProfiler GFP')], 2)}",
      'Table 4 ClinVar column under PA (within-gene AUROC, all available variants), CellProfiler ALL and GFP', T1PROF)


@lru_cache(None)
def clinvar_sig(task):
    """{setting: BH q < 0.05} for the within-gene ClinVar permutation p over all settings (#28 + #33 + #37), recomputed from the
    all-variant statistics (independent of the stars printed in table1-profile-all)."""
    srcs = [(D.RUNS / 'issue-28/reports/main/gene-balanced/clinical-within-gene.csv', None),
            (D.RUNS / 'issue-33/comparison/all-genes/gene-balanced/clinical-within-gene.csv', '_vit_s42'),
            (D.RUNS / 'issue-37/comparison-mae/all-genes/gene-balanced/clinical-within-gene.csv', '_mae_s42')]
    name = {(r['representation'], r['channel']): {'Morphology-only': 'Intensity context'}.get(r['setting'], r['setting']) for r in D.rows(D.FIG / 'table1.csv')}
    name.update({(rep, 'EMBED'): s for s, rep in R33.items()})
    p = {}
    for k, r in allv_within(task).items():   # all available variants (srcs: the earlier complete-pair reports)
        if r['stratified_AUROC'] and k in name:
            p[name[k]] = float(r['stratified_AUROC_perm_p'])
    keys = list(p)
    n, order, q, m = len(keys), sorted(range(len(keys)), key=lambda i: p[keys[i]]), [0.0] * len(keys), 1.0
    for k in range(n - 1, -1, -1):
        i = order[k]; m = min(m, p[keys[i]] * n / (k + 1)); q[i] = m
    return {s: qq < 0.05 for s, qq in zip(keys, q)}


def _pa_clinvar():
    """PA within-gene ClinVar significance (BH q < 0.05 across all settings, recomputed) against the sentence of 4_results."""
    P, im = PA_(), img(PA_())
    S = clinvar_sig('pa')
    sig = {s for s in im if S.get(s)}
    printed = {s for s in im if P[s]['pa_clinvar_sig']}
    want = ({'Cytoself'} | {s for s in im if s.startswith('SC ')}
            | {'MorphEM GFP', 'DINOv3 ViT-S GFP'})
    notsig = {'MorphEM ALL', 'DINOv3 ViT-S ALL', 'CellProfiler ALL', 'CellProfiler GFP'}
    base = [s for s in P if P[s]['group'] == 'baseline' and P[s]['pa_clinvar'] is not None]
    q = ('Under PA, pair-weighted within-gene agreement holds for SubCell, Cytoself and the protein-channel MorphEM and DINOv3 settings, '
         'but not for their all-channel versions, CellProfiler or the trivial baselines')
    ok = sig == want and not (sig & notsig) and not any(S.get(s) for s in base)
    msg = '' if printed == sig else f'; table1-profile-all stars differ from BH for {sorted(printed ^ sig)}'
    return (q if ok else f'NOT AS STATED: significant {sorted(sig)}; sentence implies {sorted(want)}; significant baselines {[s for s in base if S.get(s)]}') + msg


claim('res-pa-clinvar', RES, 'Under PA, pair-weighted within-gene agreement holds for SubCell, Cytoself and the protein-channel MorphEM and DINOv3 settings, '
      'but not for their all-channel versions, CellProfiler or the trivial baselines', _pa_clinvar,
      'Table 4 PA ClinVar column, * = BH q < 0.05 across settings (table1-profile-all; #37 rows from standard.csv)', T1PROF,
      note='Recomputed BH over all settings: SC ft 2ch/MAE PA 0.669, p = 0.002, q = 0.004, significant. Its missing star in table1-profile-all came from a conservative p < 0.05/25 bound in build_main_tables.py, fixed 2026-11-17.')
claim('res-t2-sc', RES, 'SubCell shows the strongest agreement (0.72--0.74) and Cytoself and all-channel CellProfiler the weakest (both 0.68)',
      lambda: f"SubCell shows the strongest agreement ({rng([t2a('xgb', s)[0] for s in t2set('xgb', 'image') if s.startswith('SC ')], 2)}) and Cytoself and all-channel CellProfiler the weakest ({(lambda r: ('both ' + r) if '--' not in r else r)(rng([t2a('xgb', s)[0] for s in ('Cytoself', 'CellProfiler ALL')], 2))})",
      T2A, T2G)
claim('res-t2-pa', RES, 'SubCell again shows the strongest agreement (mean within-gene AUROC 0.65--0.69, significant for all four predictors), followed by MorphEM, DINOv3, and Cytoself (0.62--0.64). CellProfiler drops sharply under unsupervised scoring (0.55--0.57, significant for at most two predictors)',
      lambda: (f"SubCell again shows the strongest agreement (mean within-gene AUROC {rng([t2a('pa', s)[0] for s in t2set('pa', 'image') if s.startswith('SC ')], 2)}, "
               f"significant for {'all four' if all(t2a('pa', s)[1] == 4 for s in t2set('pa', 'image') if s.startswith('SC ')) else 'NOT ALL FOUR'} predictors), "
               f"followed by MorphEM, DINOv3, and Cytoself ({rng([t2a('pa', s)[0] for s in t2set('pa', 'image') if s.startswith(('MorphEM', 'DINOv3', 'Cytoself'))], 2)}). "
               f"CellProfiler drops sharply under unsupervised scoring ({rng([t2a('pa', s)[0] for s in ('CellProfiler ALL', 'CellProfiler GFP')], 2)}, significant for at most {NUMW[max(t2a('pa', s)[1] for s in ('CellProfiler ALL', 'CellProfiler GFP'))]} predictor{'' if max(t2a('pa', s)[1] for s in ('CellProfiler ALL', 'CellProfiler GFP')) == 1 else 's'})"),
      T2A + ' (PA, all settings, appendix table)', T2G)
claim('res-hpa-ft', RES, 'Four-channel fine-tuned SubCell retrieves localization best (mean {mAP\\_norm} 0.079 [0.057, 0.103], 8/21 locations significant)',
      lambda: ('' if max(img(PA_()), key=lambda s: PA_()[s]['hpa'] or 0) == 'SC ft/ViT' else 'NOT BEST: ') + f"Four-channel fine-tuned SubCell retrieves localization best (mean {{mAP\\_norm}} {f(float(HPA()['SC ft/ViT']['mean_display']), 3)} [{f(float(HPA()['SC ft/ViT']['ci_lo']), 3)}, {f(float(HPA()['SC ft/ViT']['ci_hi']), 3)}], {HPA()['SC ft/ViT']['significant']}/{HPA()['SC ft/ViT']['locations']} locations significant)",
      'figures/rebuttal_v2/supp-hpa.csv (SC ft/ViT)', G28)
def _hpa_frozen_sc():
    v = {s: PA_()[s]['hpa'] for s in PA_() if s.startswith('SC frozen')}
    assert len(v) == 6, sorted(v)
    assert (min(v, key=v.get), max(v, key=v.get)) == ('SC frozen 2ch/ViT', 'SC frozen 4ch/MAE'), v
    return f"frozen SubCell ({rng(list(v.values()), 3)} with two to four channels"


claim('res-hpa-frozen', RES, 'frozen SubCell (0.044--0.071 with two to four channels', _hpa_frozen_sc,
      'Table 5 (tab:hpa_numbers) HPA mean mAP_norm, the six frozen SubCell settings (supp-hpa.csv): 2ch ViT 0.044 ... 4ch MAE 0.071', T1PROF)
claim('res-hpa-frozen2', RES, 'MorphEM (0.051--0.053), and DINOv3 ViT-S (0.057--0.058) perform comparably to protein-channel CellProfiler (0.061 [0.041, 0.086])',
      lambda: (f"MorphEM ({rng([PA_()[s]['hpa'] for s in PA_() if s.startswith('MorphEM')], 3)}), "
               f"and DINOv3 ViT-S ({rng([PA_()[s]['hpa'] for s in PA_() if s.startswith('DINOv3 ViT-S')], 3)}) perform comparably to protein-channel CellProfiler ({f(float(HPA()['CellProfiler GFP']['mean_display']), 3)} [{f(float(HPA()['CellProfiler GFP']['ci_lo']), 3)}, {f(float(HPA()['CellProfiler GFP']['ci_hi']), 3)}])"),
      'Table 5 (tab:hpa_numbers) HPA, all settings (DINOv3: ViT-S, as the Results text; ViT-B 0.056/0.064 is appendix-only); supp-hpa.csv CIs', T1PROF)
# ---- Appendix A.4 expert labels (6-4): sup-lac-every, sup-lac-ft, sup-lac-pa were inside a removed \iffalse block (never rendered in PDF)
SUP = '6-4_supp_results.tex'
FT4 = ('SC ft/ViT', 'SC ft/MAE')


@lru_cache(None)
def retention():
    """Share of complete-pair Sidak XGB hits kept under the strict (both-batch) rule, per image setting:
    complete_pair_all hits / complete_pair_any hits in the #28, #33 and #37 allele summaries. Returns (learned, CellProfiler) lists."""
    import polars as pl
    fr = [pl.read_parquet(D.RUNS / 'issue-28/reports/main/xgb/allele_summary.parquet'),
          pl.read_parquet(D.RUNS / 'issue-33/comparison/all-genes/xgb/allele_summary.parquet').filter(pl.col('representation').str.ends_with('_vit_s42')),
          pl.read_parquet(D.RUNS / 'issue-37/comparison-mae/all-genes/xgb/allele_summary.parquet').filter(pl.col('representation').str.ends_with('_mae_s42'))]
    a = pl.concat([x.select('representation', 'channel', 'hit', 'cohort') for x in fr])
    t = (a.filter(pl.col('cohort').is_in(['complete_pair_any', 'complete_pair_all'])).group_by('representation', 'channel', 'cohort')
         .agg(pl.col('hit').sum()).pivot(on='cohort', index=['representation', 'channel'], values='hit'))
    r = {(x['representation'], x['channel']): x['complete_pair_all'] / x['complete_pair_any'] for x in t.iter_rows(named=True)}
    base = ('intensity_only', 'cell_count', 'cell_count_abundance')
    learned = [v for (rep, ch), v in r.items() if rep not in base and rep != 'cellprofiler']
    assert len(learned) == 19, len(learned)   # the 21 image settings minus CellProfiler ALL/GFP
    return learned, [v for (rep, ch), v in r.items() if rep == 'cellprofiler']


RET = 'runs/issue-28/reports/main + #33/#37 all-genes xgb/allele_summary.parquet: complete_pair_all / complete_pair_any hits'
claim('sup-retention', SUP, "On complete pairs, CellProfiler keeps 49--53% of its {S}id\\'ak-rule XGBoost hits under the strict rule, against 54--85% for the learned representations",
      lambda: f"On complete pairs, CellProfiler keeps {irng([int(100 * v + 0.5) for v in retention()[1]])}% of its {{S}}id\\'ak-rule XGBoost hits under the strict rule, against {irng([int(100 * v + 0.5) for v in retention()[0]])}% for the learned representations",
      RET, 'key_numbers.retention()')
# ---- evidence table (tab:rebuttal_evidence) and A.5.8 after the 66b6e35 rewording: intensity matching (supp-track3.csv) and limits
T3 = 'figures/rebuttal_v2/supp-track3.csv (#28 t3 report sets: GFP-intensity matched vs random same-size subset)'


@lru_cache(None)
def t3():
    by = {}
    for r in D.rows(D.FIG / 'supp-track3.csv'):
        by.setdefault(r['setting'], {})[r['condition']] = r
    return {s: d for s, d in by.items() if 'GFP-intensity matched' in d and 'Random same-size subset' in d}


def t3v(s, cond, key):
    return float(t3()[s][cond][key])


def _match8():
    n = sum(t3v(s, 'GFP-intensity matched', 'xgb_hit_rate') >= t3v(s, 'Random same-size subset', 'xgb_hit_rate') for s in t3())
    words = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten']
    return f'In {words[n]} of {words[len(t3())]} settings, matching cells on protein brightness removes no more XGB hits than a random subset of the same size'


# app-ev-match8 retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
# app-ev-match-vals retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
claim('app-58-cyto', '6-5_rebuttal_appendix.tex', 'For Cytoself the two are nearly equal (31.9% vs 32.3%)',
      lambda: f"For Cytoself the two are nearly equal ({100 * t3v('Cytoself', 'GFP-intensity matched', 'xgb_hit_rate'):.1f}% vs {100 * t3v('Cytoself', 'Random same-size subset', 'xgb_hit_rate'):.1f}%)",
      T3, 'build_paper_items.py track3')
# app-ev-limit1 retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)


def _limit2():
    learned = [s for s in t3() if not s.startswith('CellProfiler')]
    d = [t3v(s, 'Random same-size subset', 'xgb_score_gene_macro') - t3v(s, 'GFP-intensity matched', 'xgb_score_gene_macro') for s in learned]
    pa = [float(re.split(r'\s*&\s*', l)[11]) for l in (D.FIG / 'supp-track3.tex').read_text().split('\n') if False]   # (PA floored values: below)
    rows_ = {}
    cur = None
    for l in (D.FIG / 'supp-track3.tex').read_text().split('\n'):
        c = [x.strip() for x in l.rstrip().rstrip('\\').split(' & ')]
        if len(c) >= 12:
            cur = c[0] or cur
            rows_[(cur, c[1])] = c
    pg, pr = rows_[('SC ft/ViT', 'GFP-intensity matched')][11], rows_[('SC ft/ViT', 'Random same-size subset')][11]
    cp = [t3v(s, 'Random same-size subset', 'xgb_score_gene_macro') - t3v(s, 'GFP-intensity matched', 'xgb_score_gene_macro') for s in t3() if s.startswith('CellProfiler')]
    return (f"Limit: continuous XGB AUROC falls up to {f(max(d), 2)} more under GFP matching than under random subsampling for the learned settings "
            f"(CellProfiler {'rises slightly' if all(-0.02 < x < 0 for x in cp) else 'CHECK: ' + rng(cp, 3)}), "
            f"and fine-tuned SubCell PA {{mAP\\_norm}} falls to {f(float(pg), 2)} vs {f(float(pr), 2)}")


# app-ev-limit2 retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)


def _nogfp_hits():
    t = (D.PAPER / '6-5_rebuttal_appendix.tex').read_text()
    hits = [int(m.group(1)) for m in re.finditer(r'& Context only & [\d.]+ & (\d+) / \d+ &', t)]
    c = PA_()['Intensity context']
    return (f"Hits remain ({irng(hits)}%, and {c['xgb_hits']}% for context-stain intensity alone with ClinVar {f(c['xgb_clinvar'], 2)} "
            f"and {int(expert_field('xgb', 'Morphology-only' if 'Morphology-only' in lac('xgb') else 'Intensity context', 'called'))} of 9 expert positives)")


# app-ev-ctx retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
def _wx(rep, ch, task='xgb'):
    return float(allv_within(task)[(rep, ch)]['stratified_AUROC'])


def _inline(table, row, task='xgb'):
    """Value of a ClinVar cell of an inline 6-5 table on all available variants (scripts/paper_build/clinical_inline_cells.py)."""
    return next(float(r['value']) for r in D.rows(ALIGN / 'inline-cells.csv')
                if r['table'] == table and r['row'] == row and r['task'] == task and r['cohort'] == 'any_available')


AEV = 'runs/issue-39/clinical-allvariants/within.csv (XGB, ClinVar coarse, all available variants)'
AEVG = 'scripts/paper_build/clinical_allvariants.py'
# app-ev-cc-expert retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
# app-ev-expert retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
# app-ev-cellcount retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
claim('app-base-cc', '6-5_rebuttal_appendix.tex', 'Cell count fails on every axis (8% hits, ClinVar 0.52, 1 of 9 expert positives)',
      lambda: (f"Cell count fails on every axis ({PA_()['Cell count (site)']['xgb_hits']}% hits, ClinVar {f(_wx('cell_count', 'SITE'), 2)}, "
               f"{int(expert_field('xgb', 'Cell count (site)', 'called'))} of 9 expert positives)"),
      AEV + ': cell count (site); Table 1 hits; supp-lacoste.csv', AEVG,
      note='Trivial-baselines paragraph of the screening section. Was "(4--8\\% hits, ClinVar 0.52--0.55, 0--1 of 9 expert positives)" with the well-level count. Well-level cell count out of the paper since 2026-11-18 (registry.EXCLUDED_SETTINGS).')
claim('app-base-gfp', '6-5_rebuttal_appendix.tex', 'except for GFP intensity (within-gene ClinVar AUROC 0.65, 8 of 9 expert positives)',
      lambda: f"except for GFP intensity (within-gene ClinVar AUROC {f(_wx('intensity_only', 'GFP'), 2)}, 8 of 9 expert positives)",
      AEV + ': Intensity GFP', AEVG, note='Trivial-baselines paragraph of the screening section (expert count as quoted).')
GRID_SETS = ('issue-33/comparison/all-genes', 'issue-37/comparison-mae/all-genes')   # all-genes report sets of the fine-tuned channel grid


def _t3r(setting, cond):
    return next(r for r in D.rows(D.FIG / 'supp-track3.csv') if r['setting'] == setting and r['condition'] == cond)


def _t3(setting):
    return _t3r(setting, 'intensity features removed')


def _t3n(cond, task):
    v = {int(float(r[f'{task}_n'])) for r in D.rows(D.FIG / 'supp-track3.csv') if r['condition'] == cond and r.get(f'{task}_available') in ('True', 'true')}
    assert len(v) == 1, (cond, task, v)
    return v.pop()


claim('app-varsets-matched', '6-3_evaluation_supp.tex', 'keep enough cells after matching (929/924, or 707/686 for four-channel matching, XGBoost/PA)',
      lambda: (f"keep enough cells after matching ({_t3n('GFP-intensity matched', 'xgb')}/{_t3n('GFP-intensity matched', 'pa')}, or "
               f"{_t3n('4-channel intensity matched', 'xgb')}/{_t3n('4-channel intensity matched', 'pa')} for four-channel matching, XGBoost/PA)"),
      'figures/rebuttal_v2/supp-track3.csv n per condition', 'build_paper_items.py track3',
      note='A.3 Variant sets, live since 8c291b6 (XGBoost / PA counts).')


# ---- audit of b3c1903 (2026-11-17), items A-L
def _ctrl(task, image=True):
    rows = [r for r in T1().values() if r.get(f'{task}_available') in ('True', 'true') and (r['group'] != 'baseline') == image or
            (not image and r.get(f'{task}_available') in ('True', 'true'))]
    vals = [float(r[f'{task}_control_hit_rate']) for r in rows if r.get(f'{task}_control_hit_rate') not in ('', None)]
    for g in GRID_SETS:   # fine-tuned channel grid rows
        t = D.csvmap(str(D.RUNS / g / 'table/table.csv'))
        vals += [float(v[f'{task}_control_hit_rate']) for k, v in t.items() if k.startswith('fine-tuned') and ('2ch' in k or '3ch' in k)]
    return vals


# aud-t3-cv-ev retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
claim('app-blind-prec', '6-5_rebuttal_appendix.tex', "precision of the learned representations' hits against these labels (0.32--0.66) is the fraction of hits",
      lambda: f"precision of the learned representations' hits against these labels ({rng([float(r['precision']) for r in ho('xgb')], 2)}) is the fraction of hits",
      'blinded precision, heldout-profile-majority3 (XGB, learned settings: adapted, frozen and retrained, no CellProfiler)', 'heldout_profile.py LABELS=majority3',
      note='A.5.10 (8778a1e) is scoped to the learned representations; the Discussion range (0.31--0.66) includes CellProfiler ALL.')
# aud-ctrl-ev retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
claim('aud-ctrl-scr', SUP, 'Under this rule, 3.6--4.2% of XGBoost control comparisons and 3.8--7.6% of PA control comparisons are called hits',
      lambda: f"Under this rule, {rng([100 * v for v in _ctrl('xgb')], 1)}% of XGBoost control comparisons and {rng([100 * v for v in _ctrl('pa')], 1)}% of PA control comparisons are called hits",
      'as aud-ctrl-ev', G28, note='Audit J.')
claim('aud-ctrl-a3', '6-3_evaluation_supp.tex', 'in-sample (3.6--4.2% under XGBoost and 3.8--7.6% under PA for the image settings)',
      lambda: f"in-sample ({rng([100 * v for v in _ctrl('xgb')], 1)}% under XGBoost and {rng([100 * v for v in _ctrl('pa')], 1)}% under PA for the image settings)",
      'as aud-ctrl-ev', G28, kind='data', note='Audit J: proposed wording, b3c1903 reads "in-sample (3.6--4.2% called hits)".')
claim('aud-dino', '6-5_rebuttal_appendix.tex', 'DINOv3 ViT-S performs on par with MorphEM (protein channel, DINOv3: 41% hits, within-gene ClinVar 0.72, 8 of 9 expert positives, HPA 0.058, MorphEM: 37%, 0.75, 9 of 9, 0.053)',
      lambda: (f"DINOv3 ViT-S performs on par with MorphEM (protein channel, DINOv3: {PA_()['DINOv3 ViT-S GFP']['xgb_hits']}% hits, within-gene ClinVar {f(_wx('dino_vits16', 'GFP'), 2)}, "
               f"{int(expert_field('xgb', 'DINOv3 ViT-S GFP', 'called'))} of 9 expert positives, HPA {f(float(HPA()['DINOv3 ViT-S GFP']['mean_display']), 3)}, "
               f"MorphEM: {PA_()['MorphEM GFP']['xgb_hits']}%, {f(_wx('vit', 'GFP'), 2)}, {int(expert_field('xgb', 'MorphEM GFP', 'called'))} of 9, "
               f"{f(float(HPA()['MorphEM GFP']['mean_display']), 3)})"),
      AEV + ': DINOv3 ViT-S GFP and MorphEM GFP; supp-hpa.csv', AEVG, note='C26 (e2 batch 2): the MorphEM values added.')


def _grid(row):
    return next(r for r in D.rows(ALIGN / 'inline-cells.csv') if r['table'] == 'tab:rebuttal_channel_grid' and r['row'] == row and r['cohort'] == 'any_available')


claim('aud-grid-cv', '6-5_rebuttal_appendix.tex', 'clinical agreement, which is highest with three channels (gene-balanced 0.82 and 0.83) and lowest with four (0.75 and 0.78)',
      lambda: (f"clinical agreement, which is highest with three channels (gene-balanced {f(float(_grid('SubCell ViT Fine-tuned AGP, DNA, GFP')['value2']), 2)} and "
               f"{f(float(_grid('SubCell MAE Fine-tuned AGP, DNA, GFP')['value2']), 2)}) and lowest with four ({f(float(_grid('SubCell ViT Fine-tuned AGP, Mito, DNA, GFP')['value2']), 2)} and "
               f"{f(float(_grid('SubCell MAE Fine-tuned AGP, Mito, DNA, GFP')['value2']), 2)})"),
      'runs/issue-39/clinical-align/inline-cells.csv (tab:rebuttal_channel_grid, gene-balanced)', 'clinical_inline_cells.py', note='Audit B.')


def _gain(arch):
    t = {}
    for g in GRID_SETS:
        t.update(D.csvmap(str(D.RUNS / g / 'table/table.csv')))
    ft = {2: f'fine-tuned 2ch {arch}', 3: f'fine-tuned 3ch {arch}', 4: f'fine-tuned 4ch {arch} (released s42)'}
    fz = {2: f'frozen 2ch {arch}', 3: f'frozen 3ch {arch}', 4: f'frozen 4ch {arch}'}
    return [float(t[ft[k]]['xgb_score_gene_macro']) - float(t[fz[k]]['xgb_score_gene_macro']) for k in (2, 3, 4)]


claim('aud-grid-gain', '6-5_rebuttal_appendix.tex', 'ViT $+0.024$, $+0.028$ and $+0.023$, MAE $+0.021$, $+0.025$ and $+0.030$',
      lambda: 'ViT ' + ', '.join(f'$+{v:.3f}$' for v in _gain('ViT')[:2]) + f" and $+{_gain('ViT')[2]:.3f}$, MAE " + ', '.join(f'$+{v:.3f}$' for v in _gain('MAE')[:2]) + f" and $+{_gain('MAE')[2]:.3f}$",
      'runs/issue-33 and issue-37 all-genes table/table.csv xgb_score_gene_macro: fine-tuned minus frozen, 2/3/4 channels', '#33/#37 comparison',
      note='Audit B: b3c1903 reads ViT +0.023 (2ch, from rounded 0.752-0.728 it is +0.024, unrounded 0.0238) and MAE +0.029 (4ch, unrounded 0.0296).')


def _retrained_2ch():
    import polars as pl
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
    from prot_loc_benchmark.benchmark.clinical_cohort import cohort_statistics
    d = D.RUNS / 'issue-3/comparison-v2-bg/all-genes'
    std = {r for r in pl.read_parquet(D.RUNS / 'issue-28/reports/main/xgb/allele_summary.parquet').filter(
        (pl.col('cohort') == 'any_available') & (pl.col('representation') == 'subcell_finetuned_vit'))['allele']}
    a = pl.read_parquet(d / 'xgb/clinical-alleles.parquet').filter(pl.col('allele').is_in(list(std)))
    st = list(a.select('representation', 'channel').unique(maintain_order=True).iter_rows())
    _, w = cohort_statistics(a, 'xgb', 'any_available', st, ['clinvar'])
    v = {r['representation']: r['stratified_AUROC'] for r in w.iter_rows(named=True)}
    return v['subcell_holdout_v1_bg_vit'], v['subcell_holdout_v1_vit']


# aud-2ch-cv (0.759 vs 0.710) retired at 4152896: the "Fine-tuning on two channels" paragraph of A.5.4 was merged away
claim('aud-ho-base', '6-5_rebuttal_appendix.tex', 'the intensity baselines also reach 0.64--0.72',
      lambda: f"the intensity baselines also reach {rng([float(r['clinvar_auc']) for r in D.heldout_profile(D.LABELS) if r['task'] == 'xgb' and r['setting'] in ('Intensity GFP', 'Intensity ALL', 'Morphology-only') and r['clinvar_auc'] not in ('', 'nan')], 2)}",
      'heldout-profile-majority3 clinvar_auc (XGB, intensity baselines; cell count 0.33-0.38)', 'heldout_profile.py', note='Audit I (b3c1903: 0.62--0.72, the PA minimum).')
claim('aud-cp-int', '6-5_rebuttal_appendix.tex', "Removing all intensity features lowers CellProfiler-ALL's hit rate from 37.4% to 27.2%, whereas removing only GFP-intensity features barely changes it (36.3%)",
      lambda: (f"Removing all intensity features lowers CellProfiler-ALL's hit rate from {100 * float(T1()['CellProfiler ALL']['xgb_hit_rate']):.1f}% to "
               f"{100 * float(_t3('CellProfiler ALL, no intensity')['xgb_hit_rate']):.1f}%, whereas removing only GFP-intensity features barely changes it "
               f"({100 * float(_t3('CellProfiler ALL, no GFP intensity')['xgb_hit_rate']):.1f}%)"),
      'table1.csv; supp-track3.csv feature-removal rows on the 980 standard set (track3_rows.py)', 'track3_rows.py', note='Audit E (b3c1903: 27.3%, 36.4% on the 981-variant CellProfiler-only set).')
claim('aud-cp-int-main', RES, "removing all intensity features reduces CellProfiler-ALL's supervised hit rate from 37.4% to 27.2%",
      lambda: f"removing all intensity features reduces CellProfiler-ALL's supervised hit rate from {100 * float(T1()['CellProfiler ALL']['xgb_hit_rate']):.1f}% to {100 * float(_t3('CellProfiler ALL, no intensity')['xgb_hit_rate']):.1f}%",
      'as aud-cp-int', 'track3_rows.py', note='Audit E.')
claim('aud-t3-cv', '6-5_rebuttal_appendix.tex', 'Fine-tuned SubCell keeps significant within-gene ClinVar agreement after matching (AUROC 0.67 and 0.66, $p_ {BH}=0.004$)',
      lambda: (f"Fine-tuned SubCell keeps significant within-gene ClinVar agreement after matching (AUROC {' and '.join(f(float(_t3r('SC ft/' + a, 'GFP-intensity matched')['xgb_clinvar_wg_AUROC']), 2) for a in ('ViT', 'MAE'))}, "
               f"$p_ {{BH}}={rng([float(_t3r('SC ft/' + a, 'GFP-intensity matched')['xgb_clinvar_wg_q']) for a in ('ViT', 'MAE')], 3)}$)"),
      'supp-track3.csv xgb_clinvar_wg_AUROC / _q (GFP-intensity matched, SC ft ViT and MAE)', 'track3_rows.py', kind='data',
      note='Audit D: proposed wording (b3c1903: "Fine-tuned SubCell keeps significant ClinVar enrichment after matching", hit-call Fisher).')
claim('aud-topk', '4_results.tex', 'restricting CellProfiler-GFP to its top 10--50 features', None, 'topk-summary.csv K', '#7 top-K', 'constant')
claim('aud-topk2', '4_results.tex', 'raises its held-out gene-balanced {mAP\\_norm} from 0.106 to 0.30--0.31',
      lambda: f"raises its held-out gene-balanced {{mAP\\_norm}} from {f(PA_()['CellProfiler GFP']['pa_score'], 3)} to {rng([topk('cellprofiler-GFP', k, 'gene_macro_floor_top') for k in (10, 25, 50)], 2)}",
      'Table 1 PA score (CellProfiler GFP); topk-summary.csv gene_macro_floor_top', '#7 top-K', kind='data',
      note='Audit F: b3c1903 reads 0.105, the top-K pipeline full-feature value, which averages both batches for three variants (FBP1 Pro284Arg, CTCF Arg283His, COMP Asn555Lys) where protocol v2 keeps one.')


claim('app-varsets', '6-3_evaluation_supp.tex', 'all analyses use all available variants (980 XGBoost, 993 PA) and gene-balanced means, including the ClinVar comparison (511 and 522 variants labelled pathogenic or benign, 32 genes with both classes)',
      lambda: (f"all analyses use all available variants ({int(float(T1()['SC ft/ViT']['xgb_n']))} XGBoost, {int(float(T1()['SC ft/ViT']['pa_n']))} PA) and gene-balanced means, including the ClinVar comparison "
               f"({allv_within('xgb')[('subcell_finetuned_vit', 'EMBED')]['n_labelled']} and {allv_within('pa')[('subcell_finetuned_vit', 'EMBED')]['n_labelled']} variants labelled pathogenic or benign, "
               f"{rng([int(r['informative_genes']) for t in ('xgb', 'pa') for r in allv_within(t).values()], 0)} genes with both classes)"),
      'table1.csv xgb_n, pa_n; runs/issue-39/clinical-allvariants/within.csv n_labelled, informative_genes (all settings)', AEVG)
# app-varsets-cp retired at bd79ab4: the "0.001--0.015 lower on complete pairs" sentence left A.3.3 (0943e58)
claim('app-varsets-strict', '6-3_evaluation_supp.tex', 'uses the variants scored in both batches of a pair (892 and 912)',
      lambda: (f"uses the variants scored in both batches of a pair ({int(float(D.csvmap(str(D.RUNS / 'issue-33/comparison/all-genes/table/table.csv'))['fine-tuned 2ch ViT']['xgb_strict_n']))} and "
               f"{int(float(D.csvmap(str(D.RUNS / 'issue-33/comparison/all-genes/table/table.csv'))['fine-tuned 2ch ViT']['pa_strict_n']))})"),
      'complete_pair_any cohort size (#33 table.csv strict_n; = supp-submitted-revised strict rows)', AEVG,
      note='Strict both-batch rule, reworded at bd79ab4 (578a4ca).')


# ---- Fig. 4 / Fig. 5 captions (6-4, bd79ab4): control-null construction, checked against the code and the run records
SRC_ROOT = Path(__file__).resolve().parents[2] / 'src/prot_loc_benchmark'
XGB_V2 = D.RUNS / 'issue-18/scoring/v2-attempt-001/scores/xgb'


def _cap_xgb_rule():
    import glob
    vals = set()
    # every released XGBoost receipt (results/scores/xgb/<setting>/<batch>/evaluation.json), which includes the v2 run
    for f in glob.glob(os.path.join(os.environ['MISLOCUS_DATA'], 'results/scores/xgb/*/*/evaluation.json')):
        j = D.json_load(Path(f))
        e = j.get('parameters', {}).get('eligibility') or j.get('eligibility') or {}

        def find(d, k):
            if isinstance(d, dict):
                if k in d:
                    return d[k]
                for v in d.values():
                    r = find(v, k)
                    if r is not None:
                        return r
        vals.add((find(j, 'train_plate_rule'), float(find(j, 'max_imbalance')), find(j, 'control_eligibility')))
    if len(vals) != 1:
        return f'NOT ONE RULE: {sorted(vals)}'
    rule, cap, elig = vals.pop()
    code = (SRC_ROOT / 'workflows/evaluations.py').read_text()
    finite = "pl.col('auroc').is_finite()" in code and "(pl.col('imbalance_ratio') <= max_imbalance)" in code
    plates = {'at_least_two_of_three': 'at least two of the three training plates'}.get(rule, f'UNKNOWN RULE {rule}')
    if elig != 'same_as_variants' or not finite:
        return f'NOT SUPPORTED: control_eligibility {elig}, finite/cap filter in code {finite}'
    return f'training on {plates}, training imbalance at most {cap:g}:1, finite AUROC'


def _cap_pa_rule():
    import re as _re
    ev = (SRC_ROOT / 'workflows/evaluations.py').read_text()
    pa = (SRC_ROOT / 'workflows/phenotypic_activity.py').read_text()
    m = _re.search(r'_enumerate_loo_groups\(frame, (\d+)\)', ev)
    w = _re.search(r'if len\(wells\) >= (\d+):', pa)
    nc = '.filter(pl.col("Metadata_Control").is_in(["NC", "PC"]))' in pa
    if not (m and w and nc):
        return 'NOT FOUND in code'
    words = {3: 'three'}
    # 67dfecc (co-author): the 50-cell rule moved to the next caption sentence (claim cap-pa-ctrl); the enumeration call must still pass 50
    if int(m.group(1)) != 50:
        return f'enumeration minimum is {m.group(1)} cells, not 50'
    return (f'For each negative- or positive-control allele with at least {words.get(int(w.group(1)), w.group(1))} eligible well positions on a plate map, '
            'each position in turn is scored as a pseudo-variant against the other positions of the same allele')


claim('cap-f4-xgb', '6-4_supp_results.tex', 'training on at least two of the three training plates, training imbalance at most 5:1, finite AUROC', _cap_xgb_rule,
      'runs/issue-18/scoring/v2-attempt-001 evaluation.json (all XGB runs: train_plate_rule, max_imbalance, control_eligibility); '
      'src/prot_loc_benchmark/workflows/evaluations.py control filter', 'evaluations.score_xgb', kind='internal')
claim('cap-f4-pa', '6-4_supp_results.tex',
      'For each negative- or positive-control allele with at least three eligible well positions on a plate map, each position in turn is scored as a pseudo-variant against the other positions of the same allele',
      _cap_pa_rule, 'src/prot_loc_benchmark/workflows/evaluations.py score_pa (_enumerate_loo_groups(frame, 50)); phenotypic_activity._enumerate_loo_groups (>= 3 wells, NC/PC)',
      'evaluations.score_pa', kind='internal')


def _cap_f5():
    r = D.json_load(D.RUNS / 'issue-28/shap-v2/receipt.json')
    g, a = (r['summary'][c]['qualified_cpu_auroc_ge_0.90'] for c in ('GFP', 'ALL'))
    filt = 'controls filtered like variants' in r['design'] and 'imbalance cap 5' in r['design']
    return f'({g} GFP and {a} ALL classifiers, computed on control comparisons filtered like variants)' if filt else 'NOT SUPPORTED: receipt design'


claim('cap-f5-n', '6-4_supp_results.tex', '(9 GFP and 6 ALL classifiers, computed on control comparisons filtered like variants)', _cap_f5,
      'runs/issue-28/shap-v2/receipt.json summary (qualified CPU AUROC >= 0.90 of 55 per channel) and design (v2 controls: imbalance cap 5, filtered like variants)',
      'scripts/rebuttal_l/control_shap.py')
# app-ev-every retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
claim('app-ev-morphem', '6-5_rebuttal_appendix.tex', 'MorphEM 0.75 vs 0.69',
      lambda: f"MorphEM {f(_wx('vit', 'GFP'), 2)} vs {f(_wx('vit', 'ALL'), 2)}", AEV + ': MorphEM GFP vs ALL', AEVG)
# app-ev-2ch retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
# app-ev-nogfp retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)


# app-retention retired: tab:rebuttal_evidence became the A.5.1 prose (13cab97)
claim('res-hpa-low', RES, 'Cytoself (0.034) and all-channel CellProfiler (0.042) score lowest', lambda: ('' if set(sorted(img(PA_()), key=lambda s: PA_()[s]['hpa'])[:2]) == {'Cytoself', 'CellProfiler ALL'} else 'NOT LOWEST: ') + f"Cytoself ({f(PA_()['Cytoself']['hpa'], 3)}) and all-channel CellProfiler ({f(PA_()['CellProfiler ALL']['hpa'], 3)}) score lowest", 'Table 5 (tab:hpa_numbers) HPA', T1PROF)
claim('res-pred-1', RES, 'Variant effect predictors.', None, 'the stray "1" is a footnote/ref artefact of text cleaning', '-', 'constant')
# ---- Discussion
claim('dis-heldout', DIS, 'remains undiminished on 24 unseen genes withheld from representation training (fine-tuned SubCell ViT AUROC 0.796 vs.\\ 0.799)',
      lambda: (f"remains undiminished on {len(D.json_load(D.RUNS / 'issue-3/comparison-v2-final/report.json')['held_out_genes'])} unseen genes withheld from representation training "
               f"(fine-tuned SubCell ViT AUROC {f(hs('SubCell ViT fine-tuned', 'retrained without held-out genes'), 3)} vs.\\ {f(hs('SubCell ViT fine-tuned', 'released (seed 42)'), 3)})"),
      HS, HSG, note="Wording \"undiminished\" kept by user decision (2026-11-18, paper cd0f965): ViT -0.003 [-0.008, +0.002] is a non-significant difference; not to be flagged again.")
claim('dis-expert', DIS, 'expert mislocalization calls overlap on only 64 variants', lambda: f"expert mislocalization calls overlap on only {lac('xgb')['SC ft/ViT']['n']} variants",
      'supp-lacoste.csv n', G28)
claim('dis-recall', DIS, 'recover nearly all expert-annotated mislocalizations and the vast majority of blinded visually annotated mislocalizations (recall 0.78--0.93 under XGBoost',
      lambda: (('recover nearly all expert-annotated mislocalizations' if min(expert_field('xgb', s, 'called') for s in img(PA_())) >= 8 else 'NOT nearly all expert positives')
               + f" and the vast majority of blinded visually annotated mislocalizations (recall {rng([float(r['recall']) for r in ho('xgb')], 2)} under XGBoost"),
      'supp-lacoste.csv TP; heldout-profile-majority3 recall (XGB, learned settings incl. retrained)', 'heldout_profile.py LABELS=majority3')
# dis-precision (blinded precision 0.31--0.66) left the Discussion at ff47d0a
# ---- captions
for fn in ('sections/figure2.tex', 'sections/figure3.tex', 'sections/figure5.tex'):
    claim(f'cap-stars-{fn}', fn, '(*** $p<0.001$, ** $p<0.01$, * $p<0.05$)', None, 'significance thresholds', '-', 'constant',
      note='Range over the released models (adapted + frozen), as res-blinded (user decision 2026-11-18).')
claim('cap-f4-stars', 'sections/figure4.tex', 'Benjamini--Hochberg-corrected significance', None, 'significance thresholds (0.001/0.01/0.05)', '-', 'constant')
# cap-f4-sperm: see _sperm_counts below (8663904 caption trim)
claim('cap-hitcall', 'sections/figure_hitcall.tex', '95 {th} percentile', None, 'definition (submitted caption)', '-', 'constant')
def _dagger_levels():
    """Dagger levels of Fig. 7: paper_style.stars applied to the within-gene BH q (build_allsettings_figures.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'items'))
    import paper_style as style
    probe = [(0.0009, '***'), (0.001, '**'), (0.009, '**'), (0.01, '*'), (0.049, '*'), (0.05, '')]
    ok = all(style.stars(q) == s for q, s in probe)
    q = 'daggers mark within-gene permutation tests (BH $q<0.05$, $0.01$, $0.001$ for'   # the \\dag symbols are dropped by clean_tex
    return q if ok else 'DAGGER THRESHOLDS DIFFER: ' + str([(q_, style.stars(q_)) for q_, _ in probe])


claim('cap-pb', 'sections/figure_pb_split.tex', 'daggers mark within-gene permutation tests (BH $q<0.05$, $0.01$, $0.001$ for',
      _dagger_levels, 'paper_style.stars thresholds (q < 0.001 / 0.01 / 0.05) used for the daggers of clinical-{xgb,pa}.pdf', 'build_allsettings_figures.py')


def _first_rater_69():
    """First rater's answers (held-out round, all 9 expert positives) from the three-rater table: diff_localization of 9."""
    pos = {r['allele'] for r in D.rows(D.RUNS / 'issue-5/labels-frozen-2026-11-10-v2/localization_labels.csv') if r.get('L0_author') in ('1', '1.0')}
    rows_ = [r for r in D.rows(D.RUNS / 'issue-34-manual/colleague/results-3raters/three-rater-answers.csv') if r['stratum'] == 'heldout' and r['allele'] in pos]
    assert {r['allele'] for r in rows_} == pos, 'expert positives missing from the held-out round'
    return sum(r['a1'] == 'diff_localization' for r in rows_), len(pos)


# retired at 27ea186 (three-rater rework of A.5.8): app-blind69 (first rater, 6 of 9), replaced by app-t8-69 (majority)

claim('int-baselines', INT, 'we evaluate four baselines based solely on fluorescence intensity or cell count',
      lambda: f"we evaluate {['zero', 'one', 'two', 'three', 'four', 'five', 'six'][len([s for s in PA_() if PA_()[s]['group'] == 'baseline'])]} baselines based solely on fluorescence intensity or cell count",
      'Table 1 (all) trivial baselines: Intensity GFP, ALL, context, Cell count site, well', T1PROF)
claim('cap-t1-chance', 'sections/table_xbt_hit_rate.tex', 'AP expected by chance 0.14', lambda: f'AP expected by chance {9 / 64:.2f}', '9/64', 'supp-lacoste.csv')
claim('cap-t1-n', 'sections/table_xbt_hit_rate.tex', '980', lambda: str(int(float(T1()['SC ft/ViT']['xgb_n']))), 'table1.csv xgb_n', G28)
claim('cap-t1-n2', 'sections/table_xbt_hit_rate.tex', '993', lambda: str(int(float(T1()['SC ft/ViT']['pa_n']))), 'table1.csv pa_n', G28)
claim('cap-any', 'sections/table_xgb_hit_rate_ANY.tex', 'percentile of the channel-matched control-null distribution', None, 'definition (submitted table, unchanged)', '-', 'constant')
claim('cap-inv', 'sections/allele_inventory_table.tex', 'Tested proteins', None, 'released crop manifest; submitted table, unchanged', 'submitted', 'constant')

# ---- Response letter (dash is an en dash)
E = '–'
claim('let-n', LET, 'all available variants (980 XGBoost, 993 retrieval)', lambda: f"all available variants ({int(float(T1()['SC ft/ViT']['xgb_n']))} XGBoost, {int(float(T1()['SC ft/ViT']['pa_n']))} retrieval)", 'table1.csv xgb_n, pa_n', G28)


def ctrl_rate(task, condition, scope='in_sample', rule=None):
    vals = [float(r['rate']) for r in D.rows(D.RUNS / 'issue-18/reports/v2-001/decomposition/control-hit-rates.csv')
            if r['condition'] == condition and r['scope'] == scope and (rule is None or r['rule'] == rule)]
    return vals


claim('let-24', LET, 'every cell of 24 genes removed', None, 'holdout_genes_v1.json', '#3', 'constant')
claim('let-rho29', LET, 'correlate with neither expert, clinical nor localization agreement (|ρ| ≤ 0.29)',
      lambda: f"correlate with neither expert, clinical nor localization agreement (|ρ| ≤ {max(abs(corr(k)) for k in ('xgb:hits~expert', 'xgb:hits~clinvar', 'xgb:hits~hpa')):.2f})",
      'scripts/paper_build/axis_correlations.py (agrees with generators/analyze_axis_correlations.py)', 'preprint rebuttal/analyze_axis_correlations.py', kind='pending')
claim('let-19', LET, 'across 19 image settings', lambda: f'across {len(img(PA_()))} image settings', 'Table 1 (all) image rows', T1PROF, kind='pending')
claim('let-pos', LET, '64 MisLocus variants overlap: 9 mislocalized (PMP22 ×3, RPS19 ×4, RP2, NR0B1) and 55 not',
      lambda: (lambda pos: f"{lac('xgb')['SC ft/ViT']['n']} MisLocus variants overlap: {len(pos)} mislocalized (PMP22 ×{sum(p.startswith('PMP22') for p in pos)}, RPS19 ×{sum(p.startswith('RPS19') for p in pos)}, RP2, NR0B1) and {lac('xgb')['SC ft/ViT']['n_neg']} not")(lac('xgb')['SC ft/ViT']['positive_alleles_called'].split(';')),
      'supp-lacoste.csv positive_alleles_called (SC ft/ViT calls all 9)', G28)
claim('let-ftvit', LET, 'recall 1.00, precision 0.27, AUROC 0.90, AP 0.62', lambda: f"recall {f(float(lac('xgb')['SC ft/ViT']['recall']), 2)}, precision {f(float(lac('xgb')['SC ft/ViT']['precision']), 2)}, AUROC {f(float(lac('xgb')['SC ft/ViT']['AUROC']), 2)}, AP {f(float(lac('xgb')['SC ft/ViT']['AP']), 2)}", 'supp-lacoste.csv (SC ft/ViT, XGB)', G28)
claim('let-pa', LET, 'fine-tuned SubCell detects 8 of 9 (precision 0.31, AUROC 0.88)', lambda: f"fine-tuned SubCell detects {lac('pa')['SC ft/ViT']['TP']} of 9 (precision {f(float(lac('pa')['SC ft/ViT']['precision']), 2)}, AUROC {f(float(lac('pa')['SC ft/ViT']['AUROC']), 2)})", 'supp-lacoste.csv (SC ft/ViT, PA)', G28)
claim('let-cc', LET, 'cell count AUROC 0.48–0.51', lambda: f"cell count AUROC {rng([PA_()[s]['xgb_auroc'] for s in PA_() if s.startswith('Cell count')], 2, E)}", 'Table 1 Expert AUROC, Cell count', T1PROF)
# retired at 27ea186 (three-rater rework of A.5.8): let-blind69 (first rater)

claim('let-3x', LET, '3xFLAG tag, HeLa cells', None, 'Lacoste et al. assay', '-', 'constant')
# retired at 27ea186 (three-rater rework of A.5.8): let-349 (three rounds, 349 items)

claim('let-162', LET, '**all 162 variants of the 24 held-out genes**', lambda: f"**all {int(float(next(r for r in D.heldout_profile())['n']))} variants of the 24 held-out genes**", 'heldout-profile.csv n', 'heldout_profile.py')
claim('let-162b', LET, 'independently scored the same 162 variants and 12 control pairs', lambda: f"independently scored the same {int(float(next(r for r in D.heldout_profile())['n']))} variants and {second_rater(r'controls called different, second rater: \d+/(\d+)')} control pairs", 'heldout-profile.csv n; colleague/results/second-rater.md', '#34 analyze_second_rater.py')
claim('let-kappa', LET, 'κ = 0.39 [0.21, 0.51]', lambda: f"κ = {second_rater(r'Cohen kappa ([\d.]+)')} [{second_rater(r'kappa gene-bootstrap 95% CI \[([\d.]+), ([\d.]+)\]')}, {second_rater(r'kappa gene-bootstrap 95% CI \[([\d.]+), ([\d.]+)\]', 2)}]", 'runs/issue-34-manual/colleague/results/second-rater.md', '#34 analyze_second_rater.py')
claim('let-thresh', LET, '(35% of variants and 6 of 12 controls called different, against 15% and 1 of 10)',
      lambda: f"({second_rater(r'different: first rater \d+ \((\d+)%\), second rater \d+ \((\d+)%\)', 2)}% of variants and {second_rater(r'second rater: (\d+)/(\d+)')} of {second_rater(r'second rater: (\d+)/(\d+)', 2)} controls called different, against {second_rater(r'different: first rater \d+ \((\d+)%\)')}% and {second_rater(r'first rater: (\d+)/(\d+)')} of {second_rater(r'first rater: (\d+)/(\d+)', 2)})",
      'second-rater.md', '#34 analyze_second_rater.py')
claim('let-both', LET, 'Both raters called 13% [8–19%] of the 150 variants', lambda: f"Both raters called {int(second_rater(r'both different (\d+)')) / int(second_rater(r'Held-out pairs rated by both \(unsure/missing excluded\): (\d+)')) * 100:.0f}% [8–19%] of the {second_rater(r'Held-out pairs rated by both \(unsure/missing excluded\): (\d+)')} variants",
      'second-rater.md (both different / rated by both); CI from #34 rater_label_sets.py', '#34', note='CI [8–19%] not recomputed here.')
# retired at 27ea186 (three-rater rework of A.5.8): let-tax-* (first-rater hit taxonomy, 39/28/20/3/1/9 and 48/14/10/3/2/22)
# retired at 27ea186 (three-rater rework of A.5.8): let-noise (first rater, 12% / 27%)

# retired at 27ea186 (three-rater rework of A.5.8): let-ctxonly (first rater, 35-38 of 72-76, 20 of 74)

for n_, q in enumerate(['gains a similar number over frozen three-channel SubCell (24–31)', 'All-channel CellProfiler is lowest (AUROC 0.72 under retrieval)',
                        None, None, None, None,   # [2]-[5] stratified rounds, kappa 0.61-0.67, hidden repeats, first-rater 19%: retired at 27ea186
                        'stricter (about 4%)', 'the paired images of all 9 expert positives']):
    if q is None:
        continue
    claim(f'let-34-{n_}', LET, q, None, 'runs/issue-34-manual (results/agreement/agreement.md, colleague/results/second-rater.md, round2/round3 analyses)', '#34 agreement.py / analyze.py / analyze_second_rater.py', 'manual')
claim('let-34-ctrl2', LET, '(about 4%)', lambda: f"(about {pc(max(float(r['xgb_control_hit_rate']) for r in T1().values()))}%)", 'table1.csv xgb_control_hit_rate', G28)
for n_, q in enumerate(['in eight of nine settings', 'fine-tuned SubCell 30.4% vs 22.4%', 'AUROC by 0.01–0.03', 'protein intensity alone detects 8 of 9 expert positives (within-gene ClinVar AUROC 0.64)',
                        '(expert-label AUROC 0.86–0.91 vs 0.79)']):
    claim(f'let-match-{n_}', LET, q, None, 'figures/rebuttal_v2/supp-track3.csv (t3-gfp vs t3-gfp_size), Table 1', '#28 track 3 + #4 plan 6b', 'manual')
claim('let-intgfp', LET, 'protein intensity alone detects 8 of 9 expert positives (within-gene ClinVar AUROC 0.64)',
      lambda: f"protein intensity alone detects {lac('xgb')['Intensity GFP']['TP']} of 9 expert positives (within-gene ClinVar AUROC {f(PA_()['Intensity GFP']['xgb_clinvar'], 2)})", 'supp-lacoste.csv TP, Table 1 ClinVar (Intensity GFP)', G28)
claim('let-learned-vs-int', LET, '(expert-label AUROC 0.86–0.91 vs 0.79)',
      lambda: f"(expert-label AUROC {rng([PA_()[s]['xgb_auroc'] for s in ('MorphEM GFP', 'DINOv3 ViT-S GFP', 'SC frozen 2ch/ViT', 'SC frozen 2ch/MAE')], 2, E)} vs {f(PA_()['Intensity GFP']['xgb_auroc'], 2)})",
      'Table 1 (all) Expert AUROC: frozen protein-channel settings (MorphEM-GFP, DINOv3-GFP, frozen 2ch SubCell) vs Intensity GFP', T1PROF,
      note='Setting set inferred (frozen GFP and DNA+GFP models); fine-tuned 2ch (0.92) and Cytoself (0.83) fall outside 0.86–0.91.')
for n_, q in enumerate(['still produce hits (8–27%)', '(within-gene ClinVar AUROC 0.55–0.59, none significant)', 'call at most 1 of the 9 expert positives', 'in 8 of 8 comparisons']):
    claim(f'let-nogfp-{n_}', LET, q, None, 'runs/issue-29/reports (context-only NOGFP settings) and Table 1', '#29 combined reports', 'manual')
claim('let-same4', LET, 'fine-tuned 0.808 [0.789, 0.829] vs frozen four-channel 0.784 [0.765, 0.806], with 9 of 9 expert positives each',
      lambda: (lambda a, b: f"fine-tuned {f(float(a['xgb_score_gene_macro']), 3)} [{f(float(a['xgb_score_gene_macro_lo']), 3)}, {f(float(a['xgb_score_gene_macro_hi']), 3)}] vs frozen four-channel {f(float(b['xgb_score_gene_macro']), 3)} [{f(float(b['xgb_score_gene_macro_lo']), 3)}, {f(float(b['xgb_score_gene_macro_hi']), 3)}], with {a['xgb_L0_pos_called']} of 9 expert positives each" if a['xgb_L0_pos_called'] == b['xgb_L0_pos_called'] else 'CALLED DIFFER')(T1()['SC ft/ViT'], T1()['SC frozen 4ch/ViT']),
      'table1.csv xgb_score_gene_macro (+ CI), xgb_L0_pos_called', G28)
claim('let-hpa4', LET, '**HPA:** 0.079 vs 0.066–0.071', lambda: f"**HPA:** {f(PA_()['SC ft/ViT']['hpa'], 3)} vs {rng([PA_()['SC frozen 4ch/ViT']['hpa'], PA_()['SC frozen 4ch/MAE']['hpa']], 3, E)}", 'Table 5 (tab:hpa_numbers) HPA', T1PROF)
claim('let-3ch', LET, 'comes from its three-channel input (0.743)', lambda: f"comes from its three-channel input ({f(PA_()['SC frozen 3ch/ViT']['xgb_score'], 3)})", 'Table 1 Score (SC frozen 3ch/ViT)', T1PROF)
for fam, lab, ref, reflab, q in (('SubCell ViT fine-tuned', 'Fine-tuned SubCell ViT', 'released (seed 42)', 'released', '| Fine-tuned SubCell ViT | 0.796 | 0.799 (released) | −0.003 [−0.008, 0.002] |'), ('SubCell MAE fine-tuned', 'Fine-tuned SubCell MAE', 'released (seed 42)', 'released', '| Fine-tuned SubCell MAE | 0.791 | 0.794 (released) | −0.003 [−0.007, 0.000] |')):
    # Cytoself (seed 42) row retired 2026-11-18: Cytoself is out of the held-out material until the seed-43 retraining
    claim(f'let-ho-tab-{fam}', LET, q, lambda fam=fam, lab=lab, ref=ref, reflab=reflab: f"| {lab} | {f(hs(fam, 'retrained without held-out genes'), 3)} | {f(hs(fam, ref), 3)} ({reflab}) | {hdiff(fam, 'difference: retrained - ' + ref)} |", HS, HSG)
for n_, q in enumerate(['−0.003 [−0.009, 0.002] |', '+0.000 [−0.005, 0.005] |', None,   # [2]: Cytoself DiD (seed 42), retired 2026-11-18
                         '(0.002 for three fine-tuned ViT seeds; 0.038 between two Cytoself seeds)',
                        '(fine-tuned SubCell ViT AUROC 0.979 vs 0.982, MAE 0.975 vs 0.977)', '(ViT +0.020 [0.009, 0.031] vs +0.024 [0.018, 0.029]; MAE +0.030 vs +0.025)',
                        '(0.751 vs 0.807) and HPA score (0.061 vs 0.077)', '(0.752 vs 0.700)', '(+0.021 vs +0.023)']):
    if q is None:
        continue
    claim(f'let-ho-{n_}', LET, q, None, 'runs/issue-3/comparison-v2-{final,mae,cyto,bg} (report.json, wide tables), runs/issue-34-manual/heldout-profile-intersection', '#3 compare script (scripts/rebuttal_a) / heldout_profile.py', 'manual')
claim('let-grid', LET, '+0.023, +0.028 and +0.023 gene-balanced XGBoost AUROC', None, 'runs/issue-33/comparison (all-genes-table.log, standard.csv)', '#33', 'manual')
claim('let-grid2', LET, 'XGBoost AUROC 0.752 / 0.772 / 0.808 and HPA 0.061 / 0.072 / 0.079',
      lambda: f"XGBoost AUROC {f(PA_()['SC ft 2ch/ViT']['xgb_score'], 3)} / {f(PA_()['SC ft 3ch/ViT']['xgb_score'], 3)} / {f(PA_()['SC ft/ViT']['xgb_score'], 3)} and HPA {f(PA_()['SC ft 2ch/ViT']['hpa'], 3)} / {f(PA_()['SC ft 3ch/ViT']['hpa'], 3)} / {f(PA_()['SC ft/ViT']['hpa'], 3)}", 'Table 1 (all) Score and HPA', T1PROF)
for n_, q in enumerate(['(+0.025 vs +0.029)', '(gene-balanced 0.83) and lowest with four (0.75)', '(AUROC 0.90–0.92)']):
    claim(f'let-grid-{n_}', LET, q, None, 'runs/issue-33/comparison (heldout, all-genes gene-balanced clinical-within-gene.csv)', '#33', 'manual')
claim('let-grid-auc', LET, '(AUROC 0.90–0.92)', lambda: f"(AUROC {rng([PA_()[s]['xgb_auroc'] for s in ('SC ft/ViT', 'SC ft 3ch/ViT', 'SC ft 2ch/ViT')], 2, E)})", 'Table 1 Expert AUROC (fine-tuned ViT 2/3/4ch)', T1PROF)
claim('let-q2', LET, '(AUROC 0.64–0.75, weighting each pathogenic–benign comparison equally)', lambda: f"(AUROC {rng(col(PA_(), img(PA_()), 'xgb_clinvar'), 2, E)}, weighting each pathogenic–benign comparison equally)", 'Table 4 ClinVar XGB', T1PROF)
def _gb_xgb(sel):
    return [float(r['m']) for k, r in _cw().items() if k[:3] == ('main', 'xgb', 'clinvar') and sel(k[3])]


claim('let-q2gb', LET, 'raises it to 0.74–0.83 for the learned image settings, against 0.46–0.64 for trivial baselines',
      lambda: (f"raises it to {rng(_gb_xgb(lambda r: r not in CA_BASE and r != 'cellprofiler'), 2, E)} for the learned image settings, "
               f"against {rng(_gb_xgb(lambda r: r in CA_BASE), 2, E)} for trivial baselines"),
      'runs/issue-39/clinical-align/clinvar-wg.csv m (XGB ClinVar, gene-balanced): learned = image settings without CellProfiler; '
      'baselines = intensity and cell count', 'scripts/paper_build/clinvar_wg.py')
claim('let-tracks', LET, 'a fixed 24-gene split', None, 'holdout_genes_v1.json', '#3', 'constant')
claim('let-rho-det', LET, '(ρ = 0.62 under XGBoost, 0.54 under retrieval)', lambda: f"(ρ = {corr('xgb:score~hpa'):.2f} under XGBoost, {corr('pa:score~hpa'):.2f} under retrieval)",
      'scripts/paper_build/axis_correlations.py (agrees with generators/analyze_axis_correlations.py)', 'preprint rebuttal/analyze_axis_correlations.py', kind='pending')
claim('let-rho-score', LET, '(ρ = −0.46 to 0.10)', lambda: (lambda v: f"(ρ = {min(v):.2f} to {max(v):.2f})".replace('-', '−'))([corr(k) for k in ('xgb:score~expert', 'xgb:score~clinvar', 'xgb:score~blinded')]), 'axis_correlations.py (XGB score vs labels)', 'preprint rebuttal/analyze_axis_correlations.py', kind='pending')
claim('let-ranks', LET, 'ranks 18th of 19 on HPA and last on retrieval, but 7th on supervised detection',
      lambda: f"ranks {ordinal(corr_rank('hpa'))} of {corr_n()} on HPA and {'last' if corr_rank('pa_score') == corr_n() else ordinal(corr_rank('pa_score'))} on retrieval, but {ordinal(corr_rank('xgb_score'))} on supervised detection", 'axis_correlations.py ranks', 'preprint rebuttal/analyze_axis_correlations.py', kind='pending')
claim('let-sdck-ho', LET, '- fine-tuned SubCell ViT 0.796 vs 0.799 (gene-balanced AUROC);', lambda: f"- fine-tuned SubCell ViT {f(hs('SubCell ViT fine-tuned', 'retrained without held-out genes'), 3)} vs {f(hs('SubCell ViT fine-tuned', 'released (seed 42)'), 3)} (gene-balanced AUROC);", HS, HSG)
claim('let-sdck-ho2', LET, '- fine-tuned SubCell MAE 0.791 vs 0.794;', lambda: f"- fine-tuned SubCell MAE {f(hs('SubCell MAE fine-tuned', 'retrained without held-out genes'), 3)} vs {f(hs('SubCell MAE fine-tuned', 'released (seed 42)'), 3)};", HS, HSG)
# let-sdck-ho3 (Cytoself 0.724 vs 0.731, seed 42) retired 2026-11-18
claim('let-dino', LET, 'ViT-S/16 (21.6M parameters, matching MorphEM) and ViT-B/16 (85.6M, matching SubCell)', None, 'model cards (DINOv3)', '-', 'constant')
claim('let-dino2', LET, '- 41% hits;', lambda: f"- {irng([PA_()[s]['xgb_hits'] for s in ('DINOv3 ViT-S GFP',)], E)}% hits;", 'Table 1 XGB Hits (DINOv3 GFP)', T1PROF)
claim('let-dino3', LET, '- within-gene ClinVar AUROC 0.71–0.72;', lambda: f"- within-gene ClinVar AUROC {rng([PA_()[s]['xgb_clinvar'] for s in ('DINOv3 ViT-S GFP',)], 2, E)};", 'Table 2/4 ClinVar', T1PROF)
claim('let-dino4', LET, '- 8–9 of 9 expert positives;', lambda: f"- {irng([expert_field('xgb', s, 'called') for s in ('DINOv3 ViT-S GFP',)], E)} of 9 expert positives;", 'supp-lacoste.csv TP', G28)
claim('let-dino5', LET, '- HPA 0.058–0.064, below fine-tuned SubCell (0.079).', lambda: f"- HPA {rng([PA_()[s]['hpa'] for s in ('DINOv3 ViT-S GFP',)], 3, E)}, below fine-tuned SubCell ({f(PA_()['SC ft/ViT']['hpa'], 3)}).", 'Table 5 (tab:hpa_numbers) HPA', T1PROF)
claim('let-int', LET, 'Intensity-only features reach 23–27% hits', lambda: f"Intensity-only features reach {irng([PA_()[s]['xgb_hits'] for s in ('Intensity GFP', 'Intensity ALL', 'Intensity context')], E)}% hits", 'Table 1 XGB Hits', T1PROF)
claim('let-cc2', LET, 'Cell count gives 4–8% hits', lambda: f"Cell count gives {irng([PA_()[s]['xgb_hits'] for s in PA_() if s.startswith('Cell count')], E)}% hits", 'Table 1 XGB Hits', T1PROF)
claim('let-cp', LET, 'lowers CellProfiler-ALL\'s hit rate from 37.4% to 27.3%', lambda: "lowers CellProfiler-ALL's hit rate from " + C[[c.id for c in C].index('aud-cp-int-main')].expect().split(' hit rate from ', 1)[1], 'as aud-cp-int-main', 'as aud-cp-int-main', note='Standard 980-variant set since the audit (27.2%).')
claim('let-cp2', LET, 'leaves it at 36.4%', lambda: f"leaves it at {pc(float(D.csvmap(str(D.RUNS / 'issue-28/reports/t3-plan2/xgb/hit-rate-table.csv'), 'representation', channel='ALL', cohort='any_available')['cellprofiler_nogfpintensity']['hit_fraction']), 1)}%", 'reports/t3-plan2 hit-rate-table.csv', 'run_reports.py --set t3-plan2')
claim('let-cp3', LET, 'draw 42% of their importance from DNA and 32% from non-GFP intensity features', None, 'runs/issue-21/importances/summary-v2/group-shares.csv', '#21', 'manual')
claim('let-36a', LET, 'changes by +0.004 (ViT) and +0.008 (MAE), expert AUROC stays at 0.91',
      lambda: f"changes by +{s36('xgb', 'fixed_vit', 'percell_vit', 'score_diff'):.3f} (ViT) and +{s36('xgb', 'fixed_mae', 'percell_mae', 'score_diff'):.3f} (MAE), expert AUROC stays at {s36('xgb', 'fixed_vit', 'percell_vit', 'expert_auc_a'):.2f}",
      'runs/issue-36/analysis/summary.json pairs (fixed vs per-cell)', '#36 analysis script')
for n_, q in enumerate(['agreement with the blinded labels is unchanged (0.93–0.95)', 'Retrieval drops slightly (ViT 0.307 vs 0.316)', 'CellProfiler-GFP stays ahead under XGBoost (+0.038)']):
    claim(f'let-36-{n_}', LET, q, None, 'runs/issue-36/analysis/{summary.json,human.csv,pa-floored.csv}', '#36 analysis script', 'manual')
claim('let-topk', LET, 'its top 10–50 features raise gene-balanced mAP_norm from 0.105 to 0.30–0.31',
      lambda: f"its top 10–50 features raise gene-balanced mAP_norm from {f(topk('cellprofiler-GFP', 10, 'gene_macro_floor_full'), 3)} to {rng([topk('cellprofiler-GFP', k, 'gene_macro_floor_top') for k in (10, 25, 50)], 2, E)}", 'topk-summary.csv', 'topk_summary.py')
claim('let-topk2', LET, '(0.398, top 25–200 features 0.38–0.41)', lambda: f"({f(topk('subcell_finetuned_vit-EMBED', 25, 'gene_macro_floor_full'), 3)}, top 25–200 features {rng([topk('subcell_finetuned_vit-EMBED', k, 'gene_macro_floor_top') for k in (25, 50, 100, 200) if topk('subcell_finetuned_vit-EMBED', k, 'gene_macro_floor_top') is not None], 2, E)})", 'topk-summary.csv (fine-tuned SubCell ViT)', 'topk_summary.py')
claim('let-topk20', LET, 'compared against 20 random feature subsets per K', None, 'topk-summary.csv n_random', 'topk.py', 'constant')
claim('let-logo', LET, 'Leave-one-control-gene-out validation gives 7.8–11.4%', None, 'runs/issue-18/reports/v2-001/decomposition/control-hit-rates.csv (scope logo)', '#18', 'manual')
NINE = ('SC ft/ViT', 'SC ft/MAE', 'Cytoself', 'SC frozen 3ch/MAE', 'SC frozen 3ch/ViT', 'MorphEM ALL', 'MorphEM GFP', 'CellProfiler ALL', 'CellProfiler GFP')
claim('let-cov2', LET, 'gene-balanced scores move by at most 0.003',
      lambda: f"gene-balanced scores move by at most {max(abs(float(r['score_sub']) - float(r['score_rev'])) for (t, s), r in sub_rev().items() if t == 'xgb'):.4f}",
      'submitted-vs-revised.csv |score_sub - score_rev| (XGB, all settings)', '#38 compare_rules.py', note='Largest move is 0.0033 (Intensity context baseline); 0.0028 for the largest image setting (MorphEM ALL). Rounds to 0.003, so a rounding-level overstatement only.')
claim('let-cpall', LET, '(37.4%; Cytoself 43.1%, fine-tuned SubCell MAE 36.5%)', lambda: f"({pc(float(T1()['CellProfiler ALL']['xgb_hit_rate']), 1)}%; Cytoself {pc(float(T1()['Cytoself']['xgb_hit_rate']), 1)}%, fine-tuned SubCell MAE {pc(float(T1()['SC ft/MAE']['xgb_hit_rate']), 1)}%)", 'table1.csv xgb_hit_rate', G28)
claim('let-strict', LET, 'it drops to 18.5%, against 21.5–25.0% for fine-tuned SubCell, MorphEM-GFP and Cytoself',
      lambda: (lambda s: f"it drops to {pc(float(s['CellProfiler ALL']['xgb_hit_rate']), 1)}%, against {rng([100 * float(s[k]['xgb_hit_rate']) for k in ('SC ft/ViT', 'SC ft/MAE', 'MorphEM GFP', 'Cytoself')], 1, E)}% for fine-tuned SubCell, MorphEM-GFP and Cytoself")(D.csvmap(str(D.FIG / 'supp-strict.csv'))),
      'figures/rebuttal_v2/supp-strict.csv xgb_hit_rate (strict all-batch rule)', G28)
claim('let-hpa', LET, '0.079 [0.057, 0.103] vs CellProfiler-GFP 0.061 [0.041, 0.086]', lambda: f"{f(float(HPA()['SC ft/ViT']['mean_display']), 3)} [{f(float(HPA()['SC ft/ViT']['ci_lo']), 3)}, {f(float(HPA()['SC ft/ViT']['ci_hi']), 3)}] vs CellProfiler-GFP {f(float(HPA()['CellProfiler GFP']['mean_display']), 3)} [{f(float(HPA()['CellProfiler GFP']['ci_lo']), 3)}, {f(float(HPA()['CellProfiler GFP']['ci_hi']), 3)}]", 'supp-hpa.csv', G28)
claim('let-hpa-low', LET, 'Cytoself (0.034) and CellProfiler-ALL (0.042) are lowest', lambda: f"Cytoself ({f(PA_()['Cytoself']['hpa'], 3)}) and CellProfiler-ALL ({f(PA_()['CellProfiler ALL']['hpa'], 3)}) are lowest", 'Table 5 (tab:hpa_numbers) HPA', T1PROF)
claim('let-sperm', LET, 'Without them it has 5 of 18, against 8 of 18 for fine-tuned SubCell',
      lambda: f"Without them it has {HPA()['CellProfiler GFP']['significant_no_sperm']} of {HPA()['CellProfiler GFP']['locations_no_sperm']}, against {HPA()['SC ft/ViT']['significant_no_sperm']} of {HPA()['SC ft/ViT']['locations_no_sperm']} for fine-tuned SubCell", 'supp-hpa.csv significant_no_sperm, locations_no_sperm', G28)
claim('let-q2b', LET, '- On 24 held-out genes (gene-balanced AUROC): fine-tuned SubCell ViT 0.796 vs 0.799, MAE 0.791 vs 0.794, Cytoself 0.724 vs 0.731.', None, 'as let-ho-*', '#3', 'manual')
BOOT = 'note row of figures/rebuttal_v2/table2auc-{xgb,pa}-all.tex (spread [CI]; predictor-auroc-boot.tex before the A.4.6 merge)'
BOOTS = 'figures/rebuttal_v2/predictor-auroc-boot-summary.csv (spread, n_boot, share of draws per top image setting)'


def boot_spread_raw(i):
    """Best-minus-worst mean predictor agreement of the image settings [CI] as printed (3 decimals), 0 = XGB, 1 = PA.
    Source: the note row of table2auc-{xgb,pa}-all.tex (since the A.4.6 merge, issue #39); predictor-auroc-boot.tex before it."""
    f = D.FIG / f"table2auc-{('xgb', 'pa')[i]}-all.tex"
    line = next((l for l in f.read_text().split('\n') if 'Image settings, best minus worst' in l), None)
    if line is not None:
        return re.findall(r'([\d.]+) \[([\d.]+), ([\d.]+)\]', line)[0]
    line = next(l for l in (D.FIG / 'predictor-auroc-boot.tex').read_text().split('\n') if l.startswith('Image settings, best minus worst'))
    return re.findall(r'([\d.]+) \[([\d.]+), ([\d.]+)\]', line)[i]


def boot_spread(i):
    """boot_spread_raw rounded as the text rounds it."""
    m = boot_spread_raw(i)
    # the table prints 3 decimals; the text rounds those half-up to 2 (0.215 -> 0.22), so return values that format that way
    from decimal import Decimal, ROUND_HALF_UP
    return tuple(float(Decimal(x).quantize(Decimal('0.01'), ROUND_HALF_UP)) for x in m)
claim('res-boot-xgb', RES, 'all image representations fall within a 0.06 AUROC range (gene-bootstrap 95% CI 0.05--0.11',
      lambda: (lambda m, lo, hi: f'all image representations fall within a {m:.2f} AUROC range (gene-bootstrap 95% CI {lo:.2f}--{hi:.2f}')(*boot_spread(0)), BOOT, 'build_predictor_bootstrap.py')
claim('res-boot-pa', RES, 'widening the spread across image representations to 0.14 (95% CI 0.07--0.20)', lambda: (lambda m, lo, hi: f'widening the spread across image representations to {m:.2f} (95% CI {lo:.2f}--{hi:.2f})')(*boot_spread(1)), BOOT, 'build_predictor_bootstrap.py')
claim('dis-boot', DIS, '(AUROC within 0.1', lambda: ('(AUROC within 0.1' if max(max(v) - min(v) for v in (col(PA_(), img(PA_()), 'xgb_auroc'), col(PA_(), img(PA_()), 'xgb_clinvar'))) < 0.1 + 1e-9 else 'NOT within 0.1'),
      'Table 1 expert AUROC (XGB, 0.83-0.92) and Table 2 within-gene ClinVar AUROC (XGB, 0.67-0.76) over the 19 image settings; the predictor mean spread is 0.064', 'build_main_tables.py',
      note='f291b24: the 0.06 is the spread of mean agreement with the four sequence predictors (Table 2); the sentence now attributes it to '
           'visual and clinical references, where the XGB spreads over the 21 image settings are 0.09 (expert AUROC 0.83-0.92) and 0.10 '
           '(within-gene ClinVar 0.66-0.76). Flagged to -49.')
claim('let-boot', LET, 'A gene bootstrap (2,000 draws, paired across settings) shows that under XGBoost the image representations are at most 0.06 apart (95% CI 0.05–0.11)',
      lambda: (lambda m, lo, hi: f'A gene bootstrap (2,000 draws, paired across settings) shows that under XGBoost the image representations are at most {m:.2f} apart (95% CI {lo:.2f}–{hi:.2f})')(*boot_spread(0)), BOOT, 'build_predictor_bootstrap.py', kind='pending')
claim('let-boot2', LET, '(0.14, CI 0.06–0.22), with fine-tuned SubCell first in 76% of draws',
      lambda: (lambda m, lo, hi: f"({m:.2f}, CI {lo:.2f}–{hi:.2f}), with fine-tuned SubCell first in {round(100 * boot_share('pa', 'SC ft/ViT'))}% of draws")(*boot_spread(1)),
      BOOTS, 'build_predictor_bootstrap.py', kind='pending')


def boot_summary_path():
    """predictor-auroc-boot-summary.csv: the paper's copy if it has one, else the committed copy of the generator output
    (evidence/repro/, written by build_predictor_bootstrap.py; the rebuild reproduces it)."""
    f = D.FIG / 'predictor-auroc-boot-summary.csv'
    return f if f.is_file() else Path(__file__).resolve().parents[1] / 'reference/evidence/repro/predictor-auroc-boot-summary.csv'


def boot_share(task, setting):
    """Share of the 2,000 bootstrap draws in which the setting is the top image setting (predictor-auroc-boot-summary.csv)."""
    for r in D.rows(boot_summary_path()):
        if r['task'] == task and r['quantity'] == 'share_top_image_setting' and r['setting'] == setting:
            return float(r['value'])
    return 0.0


claim('sup-boot-draws', SUP, '2{,}000 draws over genes, shared across settings so that differences are paired',
      lambda: f"{int(next(r for r in D.rows(boot_summary_path()))['n_boot']):,}".replace(',', '{,}') + ' draws over genes, shared across settings so that differences are paired',
      BOOTS, 'build_predictor_bootstrap.py (one rng(0) multinomial draw of the genes per replicate, applied to every setting)')
claim('sup-boot-top', SUP, 'Under XGBoost the top image setting is fine-tuned three-channel SubCell MAE in 47% of draws, fine-tuned two-channel SubCell ViT in 31% and fine-tuned three-channel SubCell ViT in 10%',
      lambda: (f"Under XGBoost the top image setting is fine-tuned three-channel SubCell MAE in {round(100 * boot_share('xgb', 'SC ft 3ch/MAE'))}% of draws, "
               f"fine-tuned two-channel SubCell ViT in {round(100 * boot_share('xgb', 'SC ft 2ch/ViT'))}% and fine-tuned three-channel SubCell ViT in {round(100 * boot_share('xgb', 'SC ft 3ch/ViT'))}%")
      if [r['setting'] for r in D.rows(boot_summary_path()) if r['task'] == 'xgb' and r['quantity'] == 'share_top_image_setting'][:3]
      == ['SC ft 3ch/MAE', 'SC ft 2ch/ViT', 'SC ft 3ch/ViT'] else 'TOP-3 ORDER CHANGED', BOOTS, 'build_predictor_bootstrap.py')
claim('let-sec44', LET, 'Section 4.1 opens', None, 'section numbers (4.1, 4.4)', '-', 'constant')
claim('let-t2auc', LET, 'Every image representation agrees with all four predictors under XGBoost (mean 0.67–0.73, all BH-significant), against 0.51–0.60 for trivial baselines',
      lambda: f"Every image representation agrees with all four predictors under XGBoost (mean {rng([t2a('xgb', s)[0] for s in t2set('xgb', 'image')], 2, E)}, all BH-significant), against {rng([t2a('xgb', s)[0] for s in t2set('xgb', 'baseline')], 2, E)} for trivial baselines",
      T2A, T2G, kind='pending')
claim('let-f1rho', LET, '(Spearman ρ = 0.96)', None, 'evidence/repro/setting-count-stats.json f1_vs_hits (21 image settings: 0.963; 19: 0.955): mean hit-call F1 '
      '(table2.csv + table2-xgb-all.tex, still generated) vs XGB hit rate', 'scripts/paper_build/setting_count_stats.py', 'manual')
for row in ('Tested proteins', 'Reference proteins', 'Variant proteins', 'Unique genes', 'Paired reference proteins', 'Paired variant proteins',
            'Median variants per paired reference protein', 'Maximum variants per paired reference protein'):
    claim(f'inv-{row}', 'sections/allele_inventory_table.tex', f"{row} & {inv(row, 1)} & {inv(row, 2)}", None,
          'designed platemaps vs released crop manifest (HF anonymous-xyz96/MisLocus@74f63113)', 'submitted table, unchanged', 'constant')
claim('cap-f4-thr', 'sections/figure4.tex', '*** \\(p<0.001\\), ** \\(p<0.01\\), * \\(p<0.05\\)'.replace('\\\\', '\\'), None, 'significance thresholds', '-', 'constant')
claim('cap-hitcall-2', 'sections/figure_hitcall.tex', 'signed $- _{10}$ of the BH-corrected $p$-value', None, 'definition', '-', 'constant')
claim('cap-hitcall-3', 'sections/figure_hitcall.tex', 'stars in the cell text mark BH-corrected $p<0.05$', None, 'definition', '-', 'constant')
claim('cap-hitcall-4', 'sections/figure_hitcall.tex', 'BH-c', None, 'definition (p < 0.05)', '-', 'constant')
claim('cap-pb-2', 'sections/figure_pb_split.tex', '(*** $p<0.001$, ** $p<0.01$, * $p<0.05$)', None, 'significance thresholds', '-', 'constant')
claim('cap-t1-ci', 'sections/table_xbt_hit_rate.tex', '95% CI', None, 'confidence level', '-', 'constant')
claim('cap-any-2', 'sections/table_xgb_hit_rate_ANY.tex', 'is below $0.05$', None, 'definition (submitted)', '-', 'constant')
claim('cap-any-3', 'sections/table_xgb_hit_rate_ANY.tex', '( {Null} $p_{95}$)', None, 'definition (submitted)', '-', 'constant')




# ---- Response letter, updated to the letter text of 2026-11-16 (live branch rebuttal-revision). Claims of kind
# "pending" depend on the blinded labels: the letter still quotes the two-rater intersection labels and is expected to
# switch to the majority of three; a difference is reported as PENDING, not as an error.
M3 = 'runs/issue-34-manual/heldout-profile-majority3/heldout-profile.csv'
M3G = 'heldout_profile.py LABELS=majority3'


def hp(task, group, setting, key='human_auc', labels=D.LABELS):
    return float(next(r for r in D.heldout_profile(labels) if r['task'] == task and r['group'] == group and r['setting'] == setting)[key])


def sub_rev_range(task, key):
    vals = [float(r[key]) for (t, s), r in sub_rev().items() if t == task and not s.startswith(('Intensity', 'Morphology', 'Cell count'))]
    return vals


claim('let-lenient-ctrl', LET, 'it called 8–10% of control comparisons hits under XGBoost (5–13% under retrieval)',
      lambda: f"it called {irng([100 * v for v in sub_rev_range('xgb', 'ctrl_sub')], E)}% of control comparisons hits under XGBoost ({irng([100 * v for v in sub_rev_range('pa', 'ctrl_sub')], E)}% under retrieval)",
      'runs/issue-38/submitted-vs-revised.csv ctrl_sub (image settings; Table 14 lenient control rates)', '#38 compare_rules.py')
claim('let-sidak', LET, 'per-batch percentile 0.95^(1/k)', None, 'definition', '-', 'constant')
claim('let-ctrl', LET, 'Control hit rates are 3.0–4.2% under XGBoost (3.8–7.6% under retrieval)',
      lambda: f"Control hit rates are {rng([float(r['xgb_control_hit_rate']) * 100 for r in T1().values()], 1, E)}% under XGBoost ({rng([float(r['pa_control_hit_rate']) * 100 for r in T1().values() if r['pa_control_hit_rate'] not in ('', 'nan')], 1, E)}% under retrieval)",
      'table1.csv {xgb,pa}_control_hit_rate', G28)
claim('let-ctrl2', LET, 'Control hit rates are 3.0–4.2% for every setting under XGBoost and 3.8–7.6% under retrieval',
      lambda: f"Control hit rates are {rng([float(r['xgb_control_hit_rate']) * 100 for r in T1().values()], 1, E)}% for every setting under XGBoost and {rng([float(r['pa_control_hit_rate']) * 100 for r in T1().values() if r['pa_control_hit_rate'] not in ('', 'nan')], 1, E)}% under retrieval",
      'table1.csv {xgb,pa}_control_hit_rate', G28)
claim('let-auroc-move', LET, 'XGBoost scores of the same variants move by at most 0.003', None, 'runs/issue-18/reports/v2-001/comparison (v1 vs v2 per-variant AUROC)', '#18', 'manual')
claim('let-expert-n', LET, 'For the 64 variants also classified by Lacoste et al. (2024) (9 mislocalized), every image representation detects 8–9 of the 9 (XGBoost AUROC 0.83–0.92), and cell-count baselines do not (0.48–0.51)',
      lambda: (f"For the {lac('xgb')['SC ft/ViT']['n']} variants also classified by Lacoste et al. (2024) ({lac('xgb')['SC ft/ViT']['n_pos']} mislocalized), every image representation detects "
               f"{irng([expert_field('xgb', s, 'called') for s in img(PA_())], E)} of the 9 (XGBoost AUROC {rng(col(PA_(), img(PA_()), 'xgb_auroc'), 2, E)}), and cell-count baselines do not ({rng([PA_()[s]['xgb_auroc'] for s in PA_() if s.startswith('Cell count')], 2, E)})"),
      'supp-lacoste.csv, Table 1 (all)', T1PROF)
claim('let-xgb-expert', LET, 'every image representation detects 8–9 of the 9, with AUROC 0.83–0.92 and average precision 0.55–0.73 (0.38 for Cytoself; 0.14 expected by chance)',
      lambda: (f"every image representation detects {irng([expert_field('xgb', s, 'called') for s in img(PA_())], E)} of the 9, with AUROC {rng(col(PA_(), img(PA_()), 'xgb_auroc'), 2, E)} and average precision "
               f"{rng([PA_()[s]['xgb_ap'] for s in img(PA_()) if s != 'Cytoself'], 2, E)} ({f(PA_()['Cytoself']['xgb_ap'], 2)} for Cytoself; {9 / 64:.2f} expected by chance)"),
      'Table 1 (all) Expert AUROC/AP; supp-lacoste.csv TP', T1PROF)
claim('let-prec', LET, 'Precision is low (0.22–0.33).** Each setting also calls 16–29 of the 55',
      lambda: f"Hit-call precision on this subset is modest ({rng([expert_field('xgb', s, 'precision') for s in img(PA_())], 2, E)}).** Each setting also calls {irng([expert_field('xgb', s, 'FP') for s in img(PA_())], E)} of the 55",
      'supp-lacoste.csv precision, FP + #33 label metrics', G28, kind='pending')
claim('let-2ch-cv', LET, 'whose score agrees better with ClinVar within genes than the four-channel one (0.74–0.75 vs 0.68–0.69)',
      lambda: f"whose score agrees better with ClinVar within genes than the four-channel one ({rng([PA_()[s]['xgb_clinvar'] for s in ('SC frozen 2ch/ViT', 'SC frozen 2ch/MAE')], 2, E)} vs {rng([PA_()[s]['xgb_clinvar'] for s in ('SC frozen 4ch/ViT', 'SC frozen 4ch/MAE')], 2, E)})",
      'Table 4 ClinVar XGB', T1PROF)
claim('let-cov', LET, '(931–932 → 980 variants under XGBoost)',
      lambda: f"({irng([float(r['n_sub']) for (t, s), r in sub_rev().items() if t == 'xgb'], E)} → {irng([float(r['n_rev']) for (t, s), r in sub_rev().items() if t == 'xgb'], E)} variants under XGBoost)",
      'runs/issue-38/submitted-vs-revised.csv n_sub, n_rev', '#38 compare_rules.py')
claim('let-hpa-diff', LET, 'The difference is +0.017 [0.000, 0.037]', None, 'runs/issue-7/hpa (paired difference)', '#7', 'manual')
claim('let-hpa-frozen', LET, '(SubCell 0.044–0.071, MorphEM 0.051–0.053, DINOv3 0.056–0.064 for ViT-S and ViT-B)',
      lambda: f"(SubCell {rng([PA_()[s]['hpa'] for s in PA_() if s.startswith('SC frozen')], 3, E)}, MorphEM {rng([PA_()[s]['hpa'] for s in PA_() if s.startswith('MorphEM')], 3, E)}, DINOv3 {rng([PA_()[s]['hpa'] for s in PA_() if s.startswith('DINOv3')], 3, E)} for ViT-S and ViT-B)",
      'Table 5 (tab:hpa_numbers) HPA', T1PROF)
claim('let-misc', LET, 'Section 4.3 now has', None, 'section number', '-', 'constant')
claim('let-sec44c', LET, 'the former Section 4.4', None, 'section number', '-', 'constant')
claim('cap-t1-ch', 'sections/table_xbt_hit_rate.tex', '2ch, 3ch, 4ch: SubCell on DNA and GFP, on AGP, DNA and GFP, or on all four channels', None,
      'definition of the channel-count notation (main Table 1 caption, 522d08d)', '-', 'constant')
claim('dis-21', DIS, 'across all 19 representations (AUROC within', lambda: f'across all {len(img(PA_()))} representations (AUROC within',
      'image settings in Table 1 (all) = adapted + frozen rows', T1PROF)
claim('dis-162', DIS, '(162 variants across 24 genes)', lambda: f"({int(float(D.heldout_profile()[0]['n']))} variants across {len(D.json_load(D.RUNS / 'issue-3/comparison-v2-final/report.json')['held_out_genes'])} genes)", 'heldout-profile n; issue-3 report held_out_genes', '#3, #34')
# pending: blinded-label numbers (letter still on the two-rater intersection labels)
claim('let-blinded', LET, '(AUROC 0.97–0.99 under XGBoost, 0.91–0.99 under retrieval), against 0.34–0.56 for the all-channel and context-stain intensity baselines and 0.81 for GFP intensity alone',
      lambda: (f"(AUROC {rng([float(r['human_auc']) for r in ho('xgb')], 2, E)} under XGBoost, {rng([float(r['human_auc']) for r in ho('pa')], 2, E)} under retrieval), against "
               f"{rng([float(r['human_auc']) for t in ('xgb', 'pa') for r in ho(t, ('baseline',), settings=('Intensity ALL', 'Morphology-only'))], 2, E)} for the all-channel and context-stain intensity baselines and "
               f"{f(hp('xgb', 'baseline', 'Intensity GFP'), 2)} for GFP intensity alone"), M3, M3G, kind='pending')
claim('let-blinded2', LET, '(AUROC 0.97–0.99 under XGBoost, 0.91–0.99 under retrieval) and their XGBoost hits recover 95–100% of them',
      lambda: f"(AUROC {rng([float(r['human_auc']) for r in ho('xgb')], 2, E)} under XGBoost, {rng([float(r['human_auc']) for r in ho('pa')], 2, E)} under retrieval) and their XGBoost hits recover {irng([100 * float(r['recall']) for r in ho('xgb')], E)}% of them",
      M3, M3G, kind='pending')
claim('let-prec2', LET, 'Precision against these labels (0.26–0.64)', lambda: f"Precision against these labels ({rng([float(r['precision']) for r in ho('xgb')], 2, E)})", M3, M3G, kind='pending')
claim('let-ho-blind', LET, 'fine-tuned SubCell ViT AUROC 0.979 vs 0.982, MAE 0.975 vs 0.977',
      lambda: f"fine-tuned SubCell ViT AUROC {f(hp('xgb', 'retrained', 'SC ft/ViT'), 3)} vs {f(hp('xgb', 'adapted', 'SC ft/ViT'), 3)}, MAE {f(hp('xgb', 'retrained', 'SC ft/MAE'), 3)} vs {f(hp('xgb', 'adapted', 'SC ft/MAE'), 3)}",
      M3, M3G, kind='pending')
claim('let-rho-labels', LET, '(ρ = 0.71, 0.50 and 0.56)', lambda: f"(ρ = {corr('pa:hpa~expert'):.2f}, {corr('pa:hpa~clinvar'):.2f} and {corr('pa:hpa~blinded'):.2f})",
      'axis_correlations.py (majority3) = evidence/issue-34/tools/analyze_axis_correlations_majority3.py', 'analyze_axis_correlations_majority3.py', kind='pending')
claim('let-rho-pa', LET, '(ρ = 0.52–0.78)', lambda: f"(ρ = {rng([corr(k) for k in ('pa:score~expert', 'pa:score~clinvar', 'pa:score~blinded')], 2, E)})",
      'axis_correlations.py (majority3)', 'analyze_axis_correlations_majority3.py', kind='pending')
claim('let-rho-xgb', LET, '(ρ = 0.00–0.38)', lambda: f"(ρ = {rng([corr(k) for k in ('xgb:hpa~expert', 'xgb:hpa~clinvar', 'xgb:hpa~blinded')], 2, E)})",
      'axis_correlations.py (majority3)', 'analyze_axis_correlations_majority3.py', kind='pending')


# ---- Appendix: blinded visual scoring (majority of three raters), the numbers the paper session changed on 2026-11-16
APP = '6-5_rebuttal_appendix.tex'
TR = 'runs/issue-34-manual/colleague/results-3raters/three-raters.md (= evidence/issue-34/third-rater/results/three-raters.md)'
TRG = 'evidence/issue-34/tools/analyze_three_raters.py'
M3 = 'runs/issue-34-manual/heldout-profile-majority3/heldout-profile.csv'
M3G = 'heldout_profile.py LABELS=majority3'


def tr(pattern, group=1):
    t = (D.RUNS / 'issue-34-manual/colleague/results-3raters/three-raters.md').read_text()
    return re.search(pattern, t).group(group)


def auroc_sets(task, setting_kind, label):
    rows_ = [r for r in D.rows(D.RUNS / 'issue-34-manual/colleague/results-3raters/model-auroc-three-raters.csv') if r['task'] == task]
    learned = [float(r[label]) for r in rows_ if not r['setting'].startswith(('cellprofiler', 'intensity_only', 'cell_count'))]
    return learned


def fixed36(task, rep, labels=D.LABELS):
    import polars as pl
    from sklearn.metrics import roc_auc_score
    lab = D.blinded_labels(labels)
    h = pl.DataFrame({'allele': list(lab), 'y': list(lab.values())}, schema={'allele': pl.String, 'y': pl.Int8})
    s = pl.read_parquet(D.RUNS / f'issue-36/reports/{task}/allele_summary.parquet').filter((pl.col('cohort') == 'any_available') & (pl.col('representation') == rep))
    j = s.select('allele', 'mean_score').drop_nulls().join(h, on='allele')
    return float(roc_auc_score(j['y'].to_numpy(), j['mean_score'].to_numpy()))


def hp(task, group, setting, key='human_auc', labels=D.LABELS):
    return float(next(r for r in D.heldout_profile(labels) if r['task'] == task and r['group'] == group and r['setting'] == setting)[key])


claim('app-kappa13', APP, 'The first and third raters agree well ($ = 0.77$, 94%)', lambda: f"The first and third raters agree well ($ = {tr(r'y1 vs y3: n=\d+, kappa ([\d.]+)')}$, {tr(r'y1 vs y3: n=\d+, kappa [\d.]+, agreement (\d+)%')}%)", TR, TRG)
claim('app-kappa2', APP, 'the second agrees moderately with both ($ = 0.39$ and $0.36$, 75--76%)',
      lambda: f"the second agrees moderately with both ($ = {tr(r'y1 vs y2: n=\d+, kappa ([\d.]+)')}$ and ${tr(r'y2 vs y3: n=\d+, kappa ([\d.]+)')}$, {irng([int(tr(r'y2 vs y3: n=\d+, kappa [\d.]+, agreement (\d+)%')), int(tr(r'y1 vs y2: n=\d+, kappa [\d.]+, agreement (\d+)%'))])}%)", TR, TRG)
claim('app-thresholds', APP, 'The second rater called 35% of the variants and 6 of 12 control pairs different, against 15--16% and 1 of 10 and 2 of 9 for the first and third rater',
      lambda: (f"The second rater called {tr(r'y2: \d+/\d+ different \((\d+)%\)')}% of the variants and {tr(r'y2 (\d+)/(\d+), y3', 1)} of {tr(r'y2 (\d+)/(\d+), y3', 2)} control pairs different, against "
               f"{irng([int(tr(r'y1: \d+/\d+ different \((\d+)%\)')), int(tr(r'y3: \d+/\d+ different \((\d+)%\)'))])}% and {tr(r'y1 (\d+)/(\d+),', 1)} of {tr(r'y1 (\d+)/(\d+),', 2)} and {tr(r'y3 (\d+)/(\d+)', 1)} of {tr(r'y3 (\d+)/(\d+)', 2)} for the first and third rater"), TR, TRG)
claim('app-maj3', APP, 'This labels 154 of the 162 variants, 27 of them clear relocalizations (18% [12, 24])',
      lambda: f"This labels {len(D.blinded_labels())} of the {int(float(D.heldout_profile()[0]['n']))} variants, {sum(D.blinded_labels().values())} of them clear relocalizations ({100 * sum(D.blinded_labels().values()) / len(D.blinded_labels()):.0f}% [12, 24])",
      'blinded_labels(majority3) from three-rater-answers.csv; CI from summarize_majority3.py (gene bootstrap)', 'evidence/issue-34/tools/summarize_majority3.py', note='The CI [12, 24] is not recomputed here (majority3-numbers.md).')
claim('app-maj3-auc', APP, '(AUROC 0.91--0.94 under XGBoost, 0.88--0.95 under PA), and their XGBoost hit calls recover 78--93% of them',
      lambda: f"(AUROC {rng([float(r['human_auc']) for r in ho('xgb')], 2)} under XGBoost, {rng([float(r['human_auc']) for r in ho('pa')], 2)} under PA), and their XGBoost hit calls recover {irng([100 * float(r['recall']) for r in ho('xgb')])}% of them", M3, M3G,
      note='Released models only (adapted + frozen, no CellProfiler; user decision 2026-11-18 via -26): the retrained rows of Table 14 are not in the range (retrained seed-43 Cytoself PA 0.829 would extend the PA range to 0.83). The recall range 78--93% is over the same released rows.')
claim('app-all3', APP, 'against the variants all three raters called clear relocalizations (14 of 136), AUROC is 0.93--0.98 under XGBoost and 0.89--0.99 under PA',
      lambda: f"against the variants all three raters called clear relocalizations ({sum(D.blinded_labels('all3').values())} of {len(D.blinded_labels('all3'))}), AUROC is {rng(auroc_sets('xgb', 'learned', 'all3'), 2)} under XGBoost and {rng(auroc_sets('pa', 'learned', 'all3'), 2)} under PA",
      'runs/issue-34-manual/colleague/results-3raters/model-auroc-three-raters.csv all3 (learned settings)', TRG, kind='data')
claim('app-inter', APP, 'against those both the first and second raters called (19 of 150), 0.97--0.99 and 0.91--0.99',
      lambda: f"against those both the first and second raters called ({sum(D.blinded_labels('intersection').values())} of {len(D.blinded_labels('intersection'))}), {rng([float(r['human_auc']) for r in ho('xgb', labels='intersection')], 2)} and {rng([float(r['human_auc']) for r in ho('pa', labels='intersection')], 2)}",
      'runs/issue-34-manual/heldout-profile-intersection/heldout-profile.csv human_auc', 'heldout_profile.py LABELS=intersection',
      note='Range over the released models (adapted + frozen), as res-blinded (user decision 2026-11-18).')
claim('app-cpall', APP, 'Among image settings, all-channel CellProfiler is lowest (AUROC 0.86 under XGBoost, 0.70 under PA)',
      lambda: ('' if all(min(ho(t, ('adapted', 'frozen', 'retrained'), exclude=()), key=lambda r: float(r['human_auc']))['setting'] == 'CellProfiler ALL'
                         for t in ('xgb', 'pa')) else 'NOT LOWEST: ')
      + f"Among image settings, all-channel CellProfiler is lowest (AUROC {f(hp('xgb', 'frozen', 'CellProfiler ALL'), 2)} under XGBoost, {f(hp('pa', 'frozen', 'CellProfiler ALL'), 2)} under PA)", M3, M3G)
claim('app-retrained', APP, '(fine-tuned SubCell ViT 0.928 vs 0.929, MAE 0.928 vs 0.926 under XGBoost, 0.931 vs 0.935 and 0.934 vs 0.934 under PA)',
      lambda: (f"(fine-tuned SubCell ViT {f(hp('xgb', 'retrained', 'SC ft/ViT'), 3)} vs {f(hp('xgb', 'adapted', 'SC ft/ViT'), 3)}, MAE {f(hp('xgb', 'retrained', 'SC ft/MAE'), 3)} vs {f(hp('xgb', 'adapted', 'SC ft/MAE'), 3)} under XGBoost, "
               f"{f(hp('pa', 'retrained', 'SC ft/ViT'), 3)} vs {f(hp('pa', 'adapted', 'SC ft/ViT'), 3)} and {f(hp('pa', 'retrained', 'SC ft/MAE'), 3)} vs {f(hp('pa', 'adapted', 'SC ft/MAE'), 3)} under PA)"), M3, M3G)
claim('app-36', APP, 'the AUROC against the blinded labels at 0.92--0.94',
      lambda: f"the AUROC against the blinded labels at {rng([fixed36(t, r) for t in ('xgb', 'pa') for r in ('subcell_fixedscale_rbg_vit', 'subcell_fixedscale_rbg_mae')], 2)}",
      'runs/issue-36/reports/{xgb,pa}/allele_summary.parquet (fixed-scale ViT/MAE) vs majority3 labels', 'key_numbers.fixed36 (same AUROC as heldout_profile.py)')
claim('app-kappa-range', APP, 'The first and third raters agree well ($ = 0.77$, 94%), and the second agrees moderately with both ($ = 0.39$ and $0.36$',
      lambda: f"The first and third raters agree well ($ = {tr(r'y1 vs y3: n=\d+, kappa ([\d.]+)')}$, 94%), and the second agrees moderately with both ($ = {tr(r'y1 vs y2: n=\d+, kappa ([\d.]+)')}$ and ${tr(r'y2 vs y3: n=\d+, kappa ([\d.]+)')}$", TR, TRG)
claim('app-maj18', APP, 'This labels 154 of the 162 variants, 27 of them clear relocalizations (18\\%', lambda: f"This labels {len(D.blinded_labels())} of the 162 variants, {sum(D.blinded_labels().values())} of them clear relocalizations ({100 * sum(D.blinded_labels().values()) / len(D.blinded_labels()):.0f}\\%", 'blinded_labels(majority3)', TRG)
# app-maj-auc2 retired: its sentence was the evidence-table row "Blinded visual scoring" (removed at 13cab97)


def _topk_n():
    return sum(D.json_load(D.RUNS / f'issue-7/topk/out/ranking-{s}.json')['eligible_inner_classifiers']
               for s in ('cellprofiler-ALL', 'cellprofiler-GFP', 'subcell_finetuned_vit-EMBED'))


claim('sup-topk-n', SUP, 'features are ranked by the eligible XGBoost classifiers of each representation (about 5,390) trained and validated within T1--T3 only',
      lambda: f"features are ranked by the eligible XGBoost classifiers of each representation (about {round(_topk_n() / 3, -1):,.0f}) trained and validated within T1--T3 only",
      'runs/issue-7/topk/out/ranking-*.json eligible_inner_classifiers (5,390 + 5,390 + 5,392); topk.py drops T4 rows before pair construction', 'topk.py')
claim('cap-f8-rand', SUP, 'mean and 95% range of 20 random feature subsets of the same size', None, 'topk.py N_RANDOM = 20 (topk-summary.csv)', 'topk.py', 'constant')
# app-expert-maj (manual mapping of kappa 0.59, 6 of 9, 2/11) replaced at 7454aa9 by app-maj-exp, which locates the sentence

# ---- #37 MAE rows of the inline channel-grid tables (Tables rebuttal_heldout_t1, rebuttal_heldout_hpa, rebuttal_channel_grid).
# Quote: the row files sent to the paper session (runs/issue-39/mae-rows). Expected: the same rows rebuilt by
# rebuild_paper_assets.py step 7 (build/paper-assets/out/mae-rows) when present. PENDING until the paper carries them.
MAE_SENT = D.RUNS / 'issue-39/mae-rows'
MAE_BUILT = Path(__file__).resolve().parents[2] / 'build/paper-assets/out/mae-rows'
MAE_SRC = ('runs/issue-37/comparison-mae/{heldout/gene-balanced.json, heldout/floored/gene-balanced.json, heldout/xgb-label-metrics-heldout.csv, '
           'all-genes/table/standard.csv, all-genes/table/hpa.csv}; hpa-retrained.csv')
MAE_GEN = 'scripts/paper_build/mae_inline_rows.py, hpa_retrained.py, heldout_t1_aligned.py'


def mae_line(name, i, base=None):
    base = base or (MAE_BUILT if (MAE_BUILT / name).is_file() else MAE_SENT)
    line = [l for l in (base / name).read_text().split('\n') if l.strip() and not l.startswith(('\\midrule', '\\multicolumn'))][i].rstrip('\\ ').rstrip()
    # values only: the paper labels the rows its own way (e.g. "SC frozen 3ch/ViT", "SC MAE, 3ch"); for the channel grid
    # the Channels column is kept, since the model column ("Fine-tuned"/"Frozen") is shared by many rows
    v = line.split(' & ', 1)[1]
    m = re.search(r'\\multicolumn\{2\}\{c\}\{(.*)\}', v)
    v = m.group(1) if m else v   # held-out minus seen: the value inside \multicolumn (before 4e8a88f)
    return re.sub(r'\\textminus(?![a-zA-Z])\s*', '-', v)   # as extract_numbers.clean_tex reads the paper


def mae_n(name):
    return len([l for l in (MAE_SENT / name).read_text().split('\n') if l.strip() and not l.startswith(('\\midrule', '\\multicolumn'))])


# tab:rebuttal_heldout_t1 is checked in full (heldout-t1-aligned.tex, one shared bootstrap draw, heldout_t1_aligned.py)
for _name in ['heldout-t1-aligned.tex', 'heldout-hpa-mae.tex', 'channel-grid-mae.tex']:
    if (MAE_SENT / _name).is_file():
        for _i in range(mae_n(_name)):
            if _name == 'channel-grid-mae.tex' and _i == 2:
                continue   # fine-tuned 4ch MAE = released SC ft/MAE, reported elsewhere
            claim(f'app-mae-{_name.split("-mae")[0].split("-aligned")[0]}-{_i}', APP, mae_line(_name, _i, MAE_SENT), (lambda n=_name, i=_i: mae_line(n, i)),
                  MAE_SRC, MAE_GEN, kind='pending')


# ---- held-out-gene section after the tab:rebuttal_heldout_t1 restructure and the merged A.5.4 paragraph (rebuttal-revision@4152896)
HO_V2 = D.RUNS / 'issue-3/comparison-v2-final/xgb-any_available-wide.parquet'


def _ho_n():
    import polars as pl
    w = pl.read_parquet(HO_V2).filter(pl.col('held_out'))
    return w['gene'].n_unique(), w.height


claim('app-ho-162', APP, 'every cell of 24 genes (162 variants) removed',
      lambda: (lambda g, n: f'every cell of {g} genes ({n} variants) removed')(*_ho_n()),
      'issue-3 comparison-v2-final xgb-any_available-wide.parquet held_out rows (all available variants)', '#3')



def _ho_gm(col):
    import polars as pl
    w = pl.read_parquet(HO_V2).filter(pl.col('held_out')).drop_nulls('score_' + col)
    return float(w.group_by('gene').agg(pl.col('score_' + col).mean())['score_' + col].mean())


claim('app-ho-seeds', APP, 'Three seeds of SC ft/ViT differ by 0.002 AUROC on the held-out genes',
      lambda: (lambda v: f'Three seeds of SC ft/ViT differ by {max(v) - min(v):.3f} AUROC on the held-out genes')([_ho_gm(c) for c in ('s42', 's43', 's44')]),
      'issue-3 comparison-v2-final xgb-any_available-wide.parquet: gene-balanced held-out AUROC of the released seeds 42/43/44 (not table rows)', '#3')

def _did_includes_zero():
    rows = [r for r in D.rows(MAE_SENT / 'heldout-t1-aligned.csv')
            if r['block'] in ('SubCell ViT', 'SubCell MAE') and r['row'].startswith('Retrained minus SC frozen')]
    assert len(rows) == 6, [r['row'] for r in rows]
    bad = [f"{r['row']} [{float(r['did_lo']):+.3f}, {float(r['did_hi']):+.3f}]" for r in rows if not float(r['did_lo']) <= 0 <= float(r['did_hi'])]
    return 'at every channel count the gains on held-out and seen genes agree within their confidence intervals' if not bad else 'NOT SUPPORTED: ' + '; '.join(bad)


claim('a54-did', APP, 'at every channel count the gains on held-out and seen genes agree within their confidence intervals', _did_includes_zero,
      'heldout-t1-aligned.csv (heldout_t1_aligned.py): Held-out minus seen of Retrained minus SC frozen {4,3,2}ch/{ViT,MAE}, all six 95% '
      'intervals include 0 (ViT -0.004 [-0.016, +0.008], -0.004 [-0.015, +0.006], -0.001 [-0.010, +0.008]; MAE +0.004 [-0.009, +0.016], '
      '-0.001 [-0.014, +0.014], -0.007 [-0.016, +0.003])', 'heldout_t1_aligned.py')

# ---- A.5.2 / A.5.8 on the majority of three raters (27ea186): Table 8 votes, unsure sensitivity, expert agreement, controls,
# hit taxonomy (taxonomy_majority.py), figure caption. Sources: three-rater-answers.csv, three-raters.md, runs/issue-39/blinded-3rater.
BL3 = D.RUNS / 'issue-39/blinded-3rater'
ANS3 = D.RUNS / 'issue-34-manual/colleague/results-3raters/three-rater-answers.csv'
TAXG = 'scripts/paper_build/generators/taxonomy_majority.py'


def _vote(r):
    """Majority of three ('different in brightness only' = same, unsure ignored) and the number of raters giving it."""
    v = [int(r[a] == 'diff_localization') for a in ('a1', 'a2', 'a3') if r[a] not in ('unsure', '')]
    k = sum(v)
    if k >= 2:
        return 'different', k, len(v)
    if len(v) - k >= 2:
        return 'same', len(v) - k, len(v)
    return None, None, len(v)


@lru_cache(None)
def _ans3():
    return {r['item']: r for r in D.rows(ANS3)}


@lru_cache(None)
def _t8_rows():
    pos = {r['allele'] for r in D.rows(D.RUNS / 'issue-5/labels-frozen-2026-11-10-v2/localization_labels.csv') if r.get('L0_author') in ('1', '1.0')}
    by_allele = {r['allele']: r for r in _ans3().values() if r['stratum'] == 'heldout'}
    assert pos <= set(by_allele), 'expert positives missing from the three-rater set'
    return {a: _vote(by_allele[a]) for a in pos}


T8 = (BL3 / 'table8/table8-rows.tex').read_text().strip().split('\n') if (BL3 / 'table8/table8-rows.tex').is_file() else []
T8_ALLELE = {'PMP22 C109R': 'PMP22_Cys109Arg', 'PMP22 L16P': 'PMP22_Leu16Pro', 'PMP22 L80P': 'PMP22_Leu80Pro', 'RP2 C86Y': 'RP2_Cys86Tyr',
             'NR0B1 N440I': 'NR0B1_Asn440Ile', 'RPS19 R101H': 'RPS19_Arg101His', 'RPS19 R62W': 'RPS19_Arg62Trp', 'RPS19 G127E': 'RPS19_Gly127Glu',
             'RPS19 V15F': 'RPS19_Val15Phe'}
for _i, _row in enumerate(T8):
    _q = X.clean_tex(_row.rstrip().rstrip('\\').rstrip())
    _name = _row.split(' & ')[0]

    def _t8_expect(row=_row, name=_name):
        lab, k, n = _t8_rows()[T8_ALLELE[name]]
        cells = row.rstrip().rstrip('\\').rstrip().split(' & ')
        cells[5] = f'{lab} ({k}/{n})'
        return X.clean_tex(' & '.join(cells))
    claim(f'app-t8-row{_i}', APP, _q, _t8_expect, 'three-rater-answers.csv (majority of three, votes k/n) + Lacoste Table S1 columns as before',
          'scripts/paper_build/generators/table8_majority.py')
claim('app-t8-69', APP, 'which is a clear localization difference for 6 of the 9',
      lambda: f"which is a clear localization difference for {sum(v[0] == 'different' for v in _t8_rows().values())} of the {len(_t8_rows())}",
      'three-rater-answers.csv majority of three on the 9 expert positives', 'table8_majority.py')


@lru_cache(None)
def _ud():
    return D.rows(D.RUNS / 'issue-39/blinded-unsure-diff/heldout-profile.csv')


def _ud_rng(task, groups):
    return [float(r['human_auc']) for r in _ud() if r['task'] == task and r['group'] in groups and r['human_auc'] not in ('', 'nan')
            and not r['setting'].startswith('CellProfiler')]


claim('app-unsure', APP, X.clean_tex('Counting them as differences labels all 162 variants (35 clear relocalizations) and lowers the AUROC of the learned representations to '
                                     '0.78--0.84 under XGBoost and 0.81--0.87 under PA, still above every intensity and cell-count baseline (0.40--0.66)'),
      lambda: X.clean_tex(f"Counting them as differences labels all {int(float(_ud()[0]['human_n']))} variants ({int(float(_ud()[0]['human_pos']))} clear relocalizations) "
                          f"and lowers the AUROC of the learned representations to {rng(_ud_rng('xgb', ('adapted', 'frozen')), 2)} under XGBoost and "
                          f"{rng(_ud_rng('pa', ('adapted', 'frozen')), 2)} under PA, still "
                          f"{'above' if min(_ud_rng('xgb', ('adapted', 'frozen')) + _ud_rng('pa', ('adapted', 'frozen'))) > max(_ud_rng('xgb', ('baseline',)) + _ud_rng('pa', ('baseline',))) else 'NOT ABOVE'} "
                          f"every intensity and cell-count baseline ({rng(_ud_rng('xgb', ('baseline',)) + _ud_rng('pa', ('baseline',)), 2)})"),
      'runs/issue-39/blinded-unsure-diff/heldout-profile.csv (heldout_profile.py LABELS=majority3_unsure_diff: an unsure answer counts as different); '
      'learned = the released models (adapted + frozen) without CellProfiler, as res-blinded (user decision 2026-11-18)', 'heldout_profile.py LABELS=majority3_unsure_diff',
      note='Range over the released models: with the retrained rows (seed-43 Cytoself PA 0.737) the PA range would read 0.74--0.87.')
# 7454aa9: the per-rater expert kappas (0.67 / 0.34 / 0.46) and the Caveat paragraph (18% [5, 48], about 4%) were removed; kappa 0.59, 6 of 9 and
# 2 of 11 now sit in one sentence of the held-out paragraph.
def _maj_exp_sentence():
    v = [_vote(r)[0] for r in _ans3().values() if r['stratum'] == 'negctrl']
    lab = [x for x in v if x is not None]
    return (f"The majority labels agree with the expert calls ($\\kappa = {tr(r'vs expert \(maj3\): kappa ([\d.]+)')}$, {tr(r'vs expert \(maj3\): kappa [\d.]+, positives (\d+)/')} "
            f"of the {tr(r'vs expert \(maj3\): kappa [\d.]+, positives \d+/(\d+)')} positives, Table~\\ref{{tab:rebuttal_positives}}) and call {lab.count('different')} of {len(lab)} "
            f"control pairs different")


claim('app-maj-exp', APP, X.clean_tex(r'The majority labels agree with the expert calls ($\kappa = 0.59$, 6 of the 9 positives, Table~\ref{tab:rebuttal_positives}) and call 2 of 11 control pairs different'),
      lambda: X.clean_tex(_maj_exp_sentence()),
      'three-raters.md "vs expert (maj3): kappa 0.59, positives 6/9"; three-rater-answers.csv stratum negctrl, majority of three (11 of 12 pairs labelled, 2 different)', TRG)


@lru_cache(None)
def _taxs():
    return json.loads((BL3 / 'taxonomy/taxonomy-majority-summary.json').read_text())


def tax_maj(task):
    t = _taxs()[f'{task}/unresolved']
    h = t['hits']
    return {k: t[k] / h for k in ('C1', 'C2', 'C3', 'C4', 'C5', 'nomaj')} | {
        'rest': (t['cell_loss'] + t['unscored'] + t['nomaj']) / h, 'noise': t['C6_in'] / h, 'noise_logo': t['C6_logo'] / h}


def _tax_sentence():
    x, p = tax_maj('xgb'), tax_maj('pa')
    q = lambda k: (pc(x[k]), pc(p[k]))  # noqa: E731
    return (f"clear relocalization ({q('C1')[0]}\\% under XGBoost, {q('C1')[1]}\\% under PA), surviving intensity matching, that is partial redistribution or other "
            f"changes not explained by GFP intensity ({q('C2')[0]}\\% and {q('C2')[1]}\\%), context stains only ({q('C4')[0]}\\% and {q('C4')[1]}\\%), a change in mean "
            f"GFP intensity ({q('C3')[0]}\\% and {q('C3')[1]}\\%), a spurious intensity shift lost under matching without a mean-intensity hit ({q('C5')[0]}\\% and "
            f"{q('C5')[1]}\\%), and lost under the random subset as well, not scored after matching or without a majority label ({q('rest')[0]}\\% and {q('rest')[1]}\\%, "
            f"of which {q('nomaj')[0]}\\% and {q('nomaj')[1]}\\% without a majority label)")


TAXS = 'runs/issue-39/blinded-3rater/taxonomy/taxonomy-majority-summary.json (xgb|pa/unresolved, seven learned settings, 162 held-out variants, pooled hits 394 / 270)'
claim('app-tax-maj', APP, X.clean_tex(_tax_sentence()) if (BL3 / 'taxonomy/taxonomy-majority-summary.json').is_file() else 'clear relocalization (41',
      lambda: X.clean_tex(_tax_sentence()), TAXS, TAXG)
claim('app-tax-noise', APP, X.clean_tex(r'corresponds to about 12\% of the XGBoost hits and 27\% of the PA hits (27\% and 36\% with leave-one-control-gene-out rates)'),
      lambda: X.clean_tex(f"corresponds to about {pc(tax_maj('xgb')['noise'])}\\% of the XGBoost hits and {pc(tax_maj('pa')['noise'])}\\% of the PA hits "
                          f"({pc(tax_maj('xgb')['noise_logo'])}\\% and {pc(tax_maj('pa')['noise_logo'])}\\% with leave-one-control-gene-out rates)"),
      TAXS + ': C6_in, C6_logo / hits', TAXG)


@lru_cache(None)
def _taxset():
    return {r['setting']: r for r in D.rows(BL3 / 'taxonomy/taxonomy-majority-per-setting.csv') if r['task'] == 'xgb' and r['mode'] == 'unresolved'}


claim('app-tax-ctx', APP, 'fine-tuned SubCell (35--37 of its 74--79 XGBoost hits',
      lambda: (lambda v, m, c: f"fine-tuned SubCell ({irng([int(v['C4']), int(m['C4'])])} of its {irng([int(v['hits']), int(m['hits'])])} XGBoost hits")(
          _taxset()['subcell_finetuned_vit/EMBED'], _taxset()['subcell_finetuned_mae/EMBED'], None),
      'taxonomy-majority-per-setting.csv xgb/unresolved C4, hits', TAXG)
claim('app-tax-ctx-cp', APP, 'all-channel CellProfiler has 20 of 75',
      lambda: f"all-channel CellProfiler has {_taxset()['cellprofiler/ALL']['C4']} of {_taxset()['cellprofiler/ALL']['hits']}",
      'taxonomy-majority-per-setting.csv xgb/unresolved cellprofiler/ALL C4, hits', TAXG)
claim('app-tax-27', APP, 'Of the 27 clear relocalizations called by the majority, 17 also differ in GFP intensity',
      lambda: (lambda m: f"Of the {m.group(1)} clear relocalizations called by the majority, {m.group(2)} also differ in GFP intensity")(
          re.search(r'Majority positives: (\d+); of these a hit of the XGB mean-GFP-intensity baseline: (\d+)', (BL3 / 'taxonomy/taxonomy-majority.md').read_text())),
      'taxonomy-majority.md: majority positives and those that are hits of the XGB mean-GFP-intensity baseline', TAXG)


def _fig_votes():
    items = ('c165', 'c106', 'c104', 'c146')
    v = [_vote(_ans3()[i]) for i in items]
    assert all(x[0] == 'different' for x in v)
    c = _vote(_ans3()['c124'])
    assert c[0] == 'same' and c[1] == 3
    return f"({', '.join(str(x[1]) for x in v[:-1])} and {v[-1][1]} of {v[0][2]} raters)"


claim('cap-fig-votes', APP, '(3, 3, 2 and 3 of 3 raters)', _fig_votes,
      'three-rater-answers.csv items c165, c106, c104, c146 (and control c124, same 3/3), as make_supp_figure_heldout.py', 'make_supp_figure_heldout.py')

def _sperm_counts():
    n = sorted({int(r['measured_gene_count']) for r in D.rows(D.FIG / 'hpa-data.csv') if r['sperm_tail'] == 'True'})
    return f'sperm-tail locations sharing {n[0]}--{n[-1]} genes'


claim('cap-f4-sperm', 'sections/figure4.tex', 'sperm-tail locations sharing 5--7 genes', _sperm_counts,
      'figures/rebuttal_v2/hpa-data.csv measured_gene_count of the sperm_tail locations (End-piece 5, Mid-piece 6, Principal-piece 7; '
      'BRAF, DIABLO, HPRT1, MAP2K2, RP2 in all three in the HPA table)', 'build_hpa_main.py')

# ---- Cytoself seed 43 retrained without the held-out genes (2a7bc42): A.5.3 text, Table 10 row, A.5.8 sentence.
# Table 9 Cytoself rows are checked with the whole table (app-mae-heldout-t1-*, heldout-t1-aligned.tex), Table 14 byte for byte.
CY43_CMP = D.RUNS / 'issue-3/comparison-v2-cyto-s43'
CY43_SRC = 'heldout-t1-aligned.csv (heldout_t1_aligned.py; runs/issue-3/comparison-v2-cyto-s43, retrained holdout_v1_s43_r2 vs released Cytoself seed 43)'


def _t1row(model):
    return next(r for r in D.rows(MAE_SENT / 'heldout-t1-aligned.csv') if r['model'] == model)


def _ho_cyto():
    a, b, d = _t1row('cyto_ho43'), _t1row('cyto_rel'), _t1row('cyto_ho43-cyto_rel')
    return X.clean_tex(f"and for Cytoself, which is trained from scratch ({float(a['held_out_score']):.3f} vs {float(b['held_out_score']):.3f}, "
                       f"paired difference ${float(d['held_out_score']):+.3f}$ [${float(d['held_out_lo']):+.3f}$, ${float(d['held_out_hi']):+.3f}$], "
                       f"held-out minus seen ${float(d['did_score']):+.3f}$ [${float(d['did_lo']):+.3f}$, ${float(d['did_hi']):+.3f}$])")


claim('app-ho-cyto43', APP, X.clean_tex(r'and for Cytoself, which is trained from scratch (0.695 vs 0.692, paired difference $+0.004$ [$-0.006$, $+0.013$], '
                                        r'held-out minus seen $-0.009$ [$-0.020$, $+0.001$])'), _ho_cyto, CY43_SRC, 'heldout_t1_aligned.py')


def _retrained_called():
    import re as _re
    called = {}
    for l in (MAE_SENT / 'heldout-t1-aligned.tex').read_text().split('\n'):
        c = [x.strip() for x in l.rstrip().rstrip('\\').split(' & ')]
        if len(c) == 6 and c[0].endswith(', retrained'):
            m = _re.search(r'\((\d+)/(\d+)\)', c[5])
            called[c[0]] = (int(m.group(1)), int(m.group(2)))
    sc = [v for k, v in called.items() if k.startswith('SC ')]
    cy = called['Cytoself, retrained']
    assert len(sc) == 6 and all(n == 9 for _, n in sc + [cy]), called
    return (f"All retrained SubCell models call {'all 9' if all(k == 9 for k, _ in sc) else 'NOT all 9'} expert positives under XGBoost, "
            f"and the retrained Cytoself calls {cy[0]}")


claim('app-ho-called', APP, 'All retrained SubCell models call all 9 expert positives under XGBoost, and the retrained Cytoself calls 8', _retrained_called,
      'Expert column of tab:rebuttal_heldout_t1 (heldout-t1-aligned.tex, positives called of 9 on the held-out genes); Cytoself retrained '
      'misses RPS19_Arg101His (comparison-v2-cyto-s43/xgb-label-metrics-heldout.csv)', 'heldout_t1_aligned.py',
      note='Replaces "All retrained models call all 9 expert positives under XGBoost" (true for SubCell only since the seed-43 Cytoself).')


@lru_cache(None)
def _hpa_cy():
    return {r['setting']: r for r in D.rows(D.RUNS / 'issue-39/cytoself-s43-restore/hpa-cytoself.csv')}


def _hc(name):
    r = _hpa_cy()[name]
    return f"{float(r['mean_display']):.3f} [{float(r['ci_lo']):.3f}, {float(r['ci_hi']):.3f}] ({r['significant']})"


claim('app-hpa-cyto43', APP, 'For Cytoself it is also unchanged (0.035 vs 0.034), although no single location remains significant (2 for the released model)',
      lambda: (lambda a, b: f"For Cytoself it is also unchanged ({float(a['mean_display']):.3f} vs {float(b['mean_display']):.3f}), although "
                            f"{'no single location remains' if int(a['significant']) == 0 else str(a['significant']) + ' locations remain'} significant "
                            f"({b['significant']} for the released model)")(_hpa_cy()['retrained Cytoself (seed 43)'], _hpa_cy()['released Cytoself (seed 43)']),
      'runs/issue-39/cytoself-s43-restore/hpa-cytoself.csv (hpa_retrained.py --cytoself; released = run-002 HPA scores of the released Cytoself, seed 43)',
      'hpa_retrained.py --cytoself')
claim('app-hpa-cyto43-row', APP, 'Cytoself & 0.034 [0.023, 0.049] (2) & 0.035 [0.024, 0.047] (0) & --',
      lambda: f"Cytoself & {_hc('released Cytoself (seed 43)')} & {_hc('retrained Cytoself (seed 43)')} & --",
      'hpa-cytoself.csv (Table 10 row: trained on all genes / retrained / frozen n.a.)', 'hpa_retrained.py --cytoself')


def _ho_cyto_blind():
    rows_ = {(r['task'], r['group']): r for r in D.heldout_profile() if r['setting'] == 'Cytoself'}
    x = (float(rows_[('xgb', 'retrained')]['human_auc']), float(rows_[('xgb', 'adapted')]['human_auc']))
    p_ = (float(rows_[('pa', 'retrained')]['human_auc']), float(rows_[('pa', 'adapted')]['human_auc']))
    return f"and Cytoself scores {x[0]:.3f} vs {x[1]:.3f} under XGBoost but {p_[0]:.3f} vs {p_[1]:.3f} under PA"


claim('app-blind-cyto43', APP, 'and Cytoself scores 0.925 vs 0.912 under XGBoost but 0.829 vs 0.882 under PA', _ho_cyto_blind,
      'heldout-profile.csv (majority of three, held-out genes): Cytoself retrained (seed 43) vs released, human_auc', 'heldout_profile.py LABELS=majority3')

# ---- set-dependent statistics after DINOv3 ViT-B left the paper (2026-11-18, registry.EXCLUDED_SETTINGS); quotes are the expected
# wording (-49 / -26 staged), the values come from the regenerated outputs
NOGFP_LM = D.RUNS / 'issue-29/reports/main28/label-metrics/label-metrics.csv'


def _ctx_rows():
    import registry as _R
    return [r for r in D.rows(NOGFP_LM) if r['channel'] == 'NOGFP' and r['cohort'] == 'any_available' and r['tier'] == 'L0_author'
            and not _R.excluded(r['representation'], r['channel'])]


def _ctx_expert():
    emb = [r for r in _ctx_rows() if r['task'] == 'xgb' and r['representation'] != 'cellprofiler']   # the context-only embeddings
    a = [float(r['AUROC']) for r in emb]; pv = [float(r['AUROC_perm_p']) for r in emb]
    called = max(int(r['TP']) for r in emb)
    rp = rng(pv, 2) if f(min(pv), 2) != f(max(pv), 2) else f(min(pv), 2)
    return X.clean_tex(f"Under XGB the context-only embeddings still rank the expert positives somewhat above negatives (AUROC {rng(a, 2)}, "
                       f"permutation $p={rp}$){' without calling them' if called <= 1 else ''}")


claim('app-ctx-expert', APP, X.clean_tex('Under XGB the context-only embeddings still rank the expert positives somewhat above negatives (AUROC 0.69, permutation $p=0.03$) without calling them'),
      _ctx_expert, 'runs/issue-29/reports/main28/label-metrics/label-metrics.csv (NOGFP, L0_author, XGB; MorphEM 0.691 p 0.027, DINOv3 ViT-S 0.689 p 0.031)', '#29 reports',
      note='Was "AUROC 0.67--0.69, permutation $p=0.03$--$0.04$" with DINOv3 ViT-B context-only (0.673, p 0.044).')
claim('app-ctx-hpa', APP, 'reach no significant HPA location (mean 0.013--0.014, 0 of 21)',
      lambda: (lambda v: ('reach no significant' if sum(k for _, k in v) == 0 else 'SOME SIGNIFICANT:') + f" HPA location (mean {rng([x for x, _ in v], 3)}, {sum(k for _, k in v)} of 21)")(
          [(float(r['mean_display']), int(r['significant'])) for r in D.rows(D.RUNS / 'issue-29/reports/main28/nogfp-table/hpa.csv')
           if r.get('channel') == 'NOGFP' and r.get('representation') != 'dino_vitb16']) if (D.RUNS / 'issue-29/reports/main28/nogfp-table/hpa.csv').is_file() else 'retrieve no HPA location (source missing)',
      'Table 12 HPA column, context-only rows (#29 nogfp-table)', '#29', note='Was 0.013--0.019 with DINOv3 ViT-B context-only (0.019).')
claim('sup-rho-hits', SUP, X.clean_tex(r'across 19 image settings XGBoost hit-rate rankings correlate with neither expert-label agreement nor clinical agreement nor localization structure ($|\rho|\le0.26$)'),
      lambda: (lambda v: X.clean_tex(f"across {corr_n()} image settings XGBoost hit-rate rankings correlate with neither expert-label agreement nor clinical agreement nor "
                                     f"localization structure ($|\\rho|\\le{math.ceil(max(abs(x) for x in v) * 100 - 1e-9) / 100:.2f}$)"))(
          [corr(k) for k in ('xgb:hits~expert', 'xgb:hits~clinvar', 'xgb:hits~hpa')]),
      'axis_correlations.py (evidence/repro/axis-correlations-noViTB.json): XGB hits vs expert -0.145, ClinVar +0.227, HPA -0.253', 'axis_correlations.py',
      note='Was 21 settings, |rho| <= 0.29 (max 0.286, ClinVar).')


def _kendall():
    d = json.loads((Path(__file__).resolve().parents[1] / 'reference/evidence/repro/setting-count-stats-noViTB.json').read_text())
    k = next(v for lab, v in d['kendall'].items() if lab.startswith('noViTB'))
    return f"0.85 and {f(k['pa'][0], 2)} over all settings" if f(k['xgb'][0], 2) == '0.85' else f"{f(k['xgb'][0], 2)} and {f(k['pa'][0], 2)} over all settings"


claim('sup-kendall', SUP, '0.85 and 0.87 over all settings', _kendall,
      'evidence/repro/setting-count-stats-noViTB.json kendall noViTB (XGB 0.848, n 23; PA 0.865, n 22)', 'setting_count_stats.py',
      note='Was 0.85 and 0.88 (21 image settings: 0.854, 0.880). The nine-core values 0.94 / 0.89 are unchanged.')


def _logo15():
    import polars as pl
    t = pl.read_csv(D.RUNS / 'issue-28/reports/main/comparison/control-logo.csv').filter((pl.col('task') == 'xgb') & (pl.col('rule') == 'sidak'))
    t = t.filter(~pl.col('representation').is_in(['intensity_only', 'cell_count', 'cell_count_abundance', 'dino_vitb16']))
    s = t.group_by('representation', 'channel').agg((pl.col('n_hits').sum() / pl.col('n_units').sum()).alias('r'))
    return f"({100 * s['r'].min():.1f}--{100 * s['r'].max():.1f}\\%, {s.height} settings)"


claim('ev-logo15', '6-3_evaluation_supp.tex', '(7.8--11.4\\%, 15 settings)', _logo15,
      'runs/issue-28/reports/main/comparison/control-logo.csv, Sidak, XGB, pooled over the held-out control genes, #28 image settings without DINOv3 ViT-B', '#28',
      note='Was "17 settings"; the range is unchanged (ViT-B GFP tied the minimum 7.78%).')

# ---- A.1 per-batch counts (tab:batch_counts, audit item 9, 2026-11-18) and the inventory counts, from the released manifests
# (scripts/paper_build/generators/batch_counts.py -> runs/issue-39/batch-counts; manifests archived by sha256 only)
BC = D.RUNS / 'issue-39/batch-counts'
BCG = 'scripts/paper_build/generators/batch_counts.py'
P61 = '6-1_dataset_preprocessing.tex'


@lru_cache(None)
def _bc():
    return json.loads((BC / 'counts.json').read_text())


for _l in [l for l in (BC / 'batch-counts.tex').read_text().split('\n') if l.startswith(('B', 'Total')) and not l.startswith('Batch') and ' & ' in l] if (BC / 'batch-counts.tex').is_file() else []:
    _q = _l.rstrip().rstrip('\\').rstrip()
    claim(f"a1-batch-{_q.split(' & ')[0]}", P61, _q, (lambda q=_q: q),
          'released manifests manifest_Batch_*.parquet: plates, cells (all rows), cohort cells (disease_wt + allele without ALK_Arg1275Gln), alleles',
          BCG, kind='pending', note='Typed table tab:batch_counts (audit item 9); the row is the generator output.')
claim('a1-genes', P61, 'including 250 reference proteins and 1,291 variants, across 282 genes',
      lambda: f"including {_bc()['references']} reference proteins and {_bc()['variants']:,} variants, across {_bc()['genes_all_alleles']} genes",
      'runs/issue-39/batch-counts/counts.json (released manifests): 250 references (250 genes), 1,291 variants (157 genes), 282 genes over all 1,541',
      BCG, kind='pending',
      note='6-1 at b27a417 reads "1,291 variants of 282 genes", which is wrong: the variants span 157 genes; 282 counts all 1,541 alleles. '
           'Equivalent correct wording: "1,291 variants of 157 genes". Expected fix from e2 / -49; the quote follows 3_dataset (dat-released).')
claim('a1-cohort-cells', INT, 'including 3,002,837 images from the biological cohort', lambda: f"including {_bc()['cohort_cells']:,} images from the biological cohort",
      'counts.json cohort_cells (released manifests; disease_wt + allele, ALK_Arg1275Gln excluded)', BCG)

# ---- A.5.6 SubCell per-cell re-extraction vs released features (user decision 2026-11-18: wording only, "score within 0.001")
I36R = D.RUNS / 'issue-36/reports'


@lru_cache(None)
def _a56_diffs():
    import polars as pl
    out = {}
    for t in ('xgb', 'pa'):
        a = pl.read_parquet(I36R / t / 'allele_summary.parquet').filter(pl.col('cohort') == 'any_available')
        for m in ('vit', 'mae'):
            j = (a.filter(pl.col('representation') == f'subcell_frozen_rbg_{m}').select('allele', pl.col('mean_score').alias('re'))
                 .join(a.filter(pl.col('representation') == f'subcell_portable_rbg_{m}').select('allele', pl.col('mean_score').alias('rel')), on='allele'))
            if t == 'pa':   # floored at 0, as the paper's PA scores
                j = j.with_columns(pl.col('re').clip(lower_bound=0), pl.col('rel').clip(lower_bound=0))
            g = j.with_columns(gene=pl.col('allele').str.split('_').list.first()).group_by('gene').agg(pl.col('re').mean(), pl.col('rel').mean())
            out[(t, m)] = (abs(g['re'].mean() - g['rel'].mean()), float((j['re'] - j['rel']).abs().max()))
    return out


claim('a56-within', APP, 'whose gene-balanced scores are within 0.001 of those of the released features',
      lambda: ('whose gene-balanced scores are within 0.001 of those of the released features' if max(v[0] for v in _a56_diffs().values()) < 0.001
               else f"NOT within 0.001: max gene-balanced difference {max(v[0] for v in _a56_diffs().values()):.4f}"),
      'runs/issue-36/reports/{xgb,pa}/allele_summary.parquet: per-cell re-extraction (subcell_frozen_rbg_*) vs released (subcell_portable_rbg_*), '
      'gene-balanced score |diff|: XGB ViT 0.00013, MAE 0.00099; PA (floored) ViT 0.00048, MAE 0.00066. Per variant the scores differ by up to '
      '0.046 (XGB) and 0.072 (PA), mean 0.003-0.005; the features are bit-identical in the pilot (checks/pilot-{vit,mae}.json, 48 cells per batch)',
      'issue-36 reports', kind='pending',
      note='A.5.6 wording (user decision 2026-11-18, -26): "reproduces the released features exactly" -> "... score within 0.001 of the released '
           'features". True for the gene-balanced scores (max 0.00099, MAE XGB), not for every per-variant score.')

# ---- well-level cell count out of the paper (2026-11-18): baseline count in the abstract
claim('abs-baselines', ABS, 'alongside four intensity and cell-count baselines',
      lambda: f"alongside {['zero', 'one', 'two', 'three', 'four', 'five', 'six'][len([x for x in PA_() if PA_()[x]['group'] == 'baseline'])]} intensity and cell-count baselines",
      'Table 1 (all) trivial baselines: Intensity GFP, ALL, context, Cell count (site)', T1PROF, note='Was "five" with the well-level cell count.')

# ---- e2 fix batch 2 (2026-11-18): new numbers in 6-4 / 6-5 sentences, expected wording
def _ho_cv_learned():
    v = [float(r['clinvar_auc']) for r in D.heldout_profile() if r['task'] == 'xgb' and r['group'] in ('adapted', 'frozen', 'retrained')
         and not r['setting'].startswith('CellProfiler') and r['clinvar_auc'] not in ('', 'nan')]
    return f"It is higher for most settings (XGBoost {rng(v, 2)} for learned image settings)"


claim('b2-ho-cv', APP, 'It is higher for most settings (XGBoost 0.69--0.93 for learned image settings)', _ho_cv_learned,
      'heldout-profile.csv clinvar_auc (XGB, learned image settings incl. the retrained rows: SC frozen 4ch/ViT 0.69 to retrained Cytoself 0.93)',
      'heldout_profile.py', note='C34. User decision 2026-11-18: this range is over the released, frozen and retrained learned rows (the retrained '
           'Cytoself gives the 0.93); released and frozen rows only would give 0.69--0.92. The blinded-label ranges stay released and frozen only.')
claim('b2-topk-rand', SUP, 'from 0.076 to 0.13--0.17',
      lambda: (lambda v: f"from 0.076 to {rng(v, 2)}")([float(r['gene_macro_floor_rand_mean']) for r in D.rows(D.RUNS / 'issue-7/topk/out/topk-summary.csv') if r['setting'] == 'cellprofiler-ALL']),
      'runs/issue-7/topk/out/topk-summary.csv gene_macro_floor_rand_mean, CellProfiler-ALL, K = 10..200 (0.151, 0.161, 0.164, 0.166, 0.132)', 'topk_summary.py',
      note='C8: "0.15--0.17" holds for K <= 100 only.')
claim('b2-rule-expert', SUP, 'expert AUROC (by up to 0.04 for the image settings)',
      lambda: (lambda d: f"expert AUROC (by up to {math.ceil(d * 100 - 1e-9) / 100:.2f} for the image settings)")(
          max(abs(float(r['expert_sub']) - float(r['expert_rev'])) for r in D.rows(D.RUNS / 'issue-38/submitted-vs-revised.csv')
              if r['task'] == 'xgb' and r['expert_sub'] and not r['setting'].startswith(('Intensity', 'Morphology', 'Cell count')) and 'ViT-B' not in r['setting'])),
      'runs/issue-38/submitted-vs-revised.csv expert_sub vs expert_rev, XGB image settings: max 0.039 (SC frozen 4ch/ViT 0.865 vs 0.905)', 'compare_rules_38.py', note='C4')
claim('b2-ho-did', APP, X.clean_tex(r'(held-out minus seen $-0.004$ [$-0.016$, $+0.008$])'),
      lambda: (lambda r: X.clean_tex(f"(held-out minus seen ${float(r['did_score']):+.3f}$ [${float(r['did_lo']):+.3f}$, ${float(r['did_hi']):+.3f}$])"))(
          next(r for r in D.rows(MAE_SENT / 'heldout-t1-aligned.csv') if r['model'] == 'vit_ho4-vit_fz4')),
      'heldout-t1-aligned.csv vit_ho4-vit_fz4 did', 'heldout_t1_aligned.py', note='C17')
claim('b2-ho-hpa-sig', APP, 'although three models keep fewer significant locations (four-channel ViT 6 and MAE 7 instead of 8, three-channel MAE 5 instead of 6)', None,
      'Table 11 (tab:rebuttal_heldout_hpa): SC ft/ViT 8 -> 6, SC ft/MAE 8 -> 7, SC ft 3ch/MAE 6 -> 5 (3ch ViT, 2ch ViT, 2ch MAE 5 -> 5)', 'hpa_retrained.py', 'manual', note='C20')


# ------------------------------------------------------------------ clinical-align (2026-11-17): every within-gene star on the Table 2 convention
# two-sided within-gene permutation (2000, seed 0), BH per task x label source x statistic over all scored settings (26 XGB, 23 PA);
# source runs/issue-39/clinical-align/clinvar-wg.csv (scripts/paper_build/clinvar_wg.py) and inline-cells.csv (clinical_inline_cells.py)
ALIGN = D.RUNS / 'issue-39/clinical-align'
CA_SRC, CA_GEN = 'runs/issue-39/clinical-align/clinvar-wg.csv (family main / nogfp)', 'scripts/paper_build/clinvar_wg.py'
CA_BASE = {'intensity_only', 'cell_count', 'cell_count_abundance'}


@lru_cache(None)
def _cw():
    return {(r['family'], r['task'], r['predictor'], r['representation'], r['channel']): r for r in D.rows(ALIGN / 'clinvar-wg.csv')
            if r['cohort'] == 'any_available'}


@lru_cache(None)
def _ca_names():
    import ast
    t = ast.parse((Path(__file__).resolve().parents[1] / 'reference/evidence/issue-39/clinical-tests-comparison/compare_tests.py').read_text())
    n = next(ast.literal_eval(x.value) for x in t.body if isinstance(x, ast.Assign) and getattr(x.targets[0], 'id', '') == 'NAMES')
    return {v: k for k, v in n.items()}


def _ca_star(q):
    return '$^{*}$' if float(q) < 0.05 else ''


def _ca_t7():
    """Every ClinVar cell of hits-screening.tex (Table 7) = clinvar-wg weighted / gene-balanced AUROC with the BH star."""
    bad, n = [], 0
    for l in (D.PAPER / 'figures/rebuttal_v2/hits-screening.tex').read_text().split('\n'):
        c = [x.strip() for x in l.rstrip().rstrip('\\').split(' & ')]
        if len(c) not in (13, 15) or c[0] not in _ca_names():
            continue
        cols = (7, 14) if len(c) == 15 else (6, 12)   # ClinVar columns with / without the Rank column
        for task, cell in (('xgb', c[cols[0]]), ('pa', c[cols[1]])):
            k = _ca_names()[c[0]]
            r = _cw().get(('main', task, 'clinvar', *k))
            exp = ('n/m' if c[0] == 'Intensity GFP' else '--') if r is None else f"{float(r['w']):.2f}{_ca_star(r['q_w'])} / {float(r['m']):.2f}{_ca_star(r['q_m'])}"
            n += 1
            if cell != exp:
                bad.append(f'{c[0]} {task}: {cell} -> {exp}')
    return n, bad


def _ca_ok(quote, check):
    n, bad = check()
    return quote if n and not bad else f'NOT SUPPORTED ({len(bad)} of {n} cells): ' + '; '.join(bad)


def _ca_inline(table):
    return [r for r in D.rows(ALIGN / 'inline-cells.csv') if r['table'] == table and r['cohort'] == 'any_available']


def _ca_t13():
    import subprocess
    r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / 'check_inline_clinical.py'), str(D.PAPER / APP), str(ALIGN / 'inline-cells.csv')],
                       capture_output=True, text=True)
    lines = r.stdout.split('\n')
    grid = [l for l in lines if 'channel grid' in l]
    ctx = [l for l in lines if 'context-only' in l]
    return grid, ctx


def _ca_cells(which):
    grid, ctx = _ca_t13()
    rows = grid if which == 'grid' else ctx
    return len(rows), [l[4:] for l in rows if l.startswith('BAD')]


CA_T7 = X.clean_tex(r'$^{*}$two-sided within-gene permutation test, BH $q<0.05$ over all settings of the task, separately for each weighting')
claim('ca-t7-caption', SUP, CA_T7, lambda: _ca_ok(CA_T7, _ca_t7), CA_SRC + ' q_w / q_m', CA_GEN,
      note='Caption of tab:rebuttal_hits_detail (Table 4, hits-screening) in 6-4 since the hit-call block moved to A.4 (edc7dc3); '
           'the stars were a one-sided unadjusted p before clinical-align.')
claim('ca-t7-cells', 'figures/rebuttal_v2/hits-screening.tex', 'weighted / gene-balanced', lambda: _ca_ok('weighted / gene-balanced', _ca_t7),
      CA_SRC + ': every ClinVar cell (value and star) of Table 7', 'extend_channel_grid.gb_clinvar_cell + hits_tables.py', kind='pending')
# ca-t7-range retired: the Table 4 (hits-screening) caption sentence moved into A.4.1 (ca-a52-gb), edc7dc3
CA_T13 = X.clean_tex(r'($^{*}$BH $q<0.05$, two-sided within-gene permutation test as in Table~\ref{tab:predictors_pa})')
claim('ca-a52-gb', SUP, 'Weighting each reference gene equally instead of each pathogenic-benign comparison gives within-gene ClinVar AUROC 0.71--0.83 for the image settings under XGBoost and keeps the trivial baselines lower (0.48--0.62)',
      lambda: (f"Weighting each reference gene equally instead of each pathogenic-benign comparison gives within-gene ClinVar AUROC "
               f"{rng(_gb_xgb(lambda r: r not in CA_BASE), 2)} for the image settings under XGBoost and keeps the trivial baselines lower "
               f"({rng(_gb_xgb(lambda r: r in CA_BASE), 2)})"),
      CA_SRC + ' m (XGB ClinVar, gene-balanced), 19 image settings and the 4 baselines (was 0.47--0.62 with the well-level count)', CA_GEN,
      note='A.4.1 text since edc7dc3 (moved from the hits-screening caption).')
claim('ca-t13-caption', APP, CA_T13,
      lambda: (CA_T13 if all(float(r['p']) < 0.05 and float(r['p2']) < 0.05 for r in _ca_inline('tab:rebuttal_channel_grid')) and not _ca_cells('grid')[1]
               else f"NOT SUPPORTED: max q {max(max(float(r['p']), float(r['p2'])) for r in _ca_inline('tab:rebuttal_channel_grid')):.4f}, cells {_ca_cells('grid')[1]}"),
      'runs/issue-39/clinical-align/inline-cells.csv (tab:rebuttal_channel_grid, p / p2 = BH q of the main family)', 'clinical_inline_cells.py + check_inline_clinical.py',
      kind='pending', note='Table 13: every cell starred (all q < 0.05, max 0.0007); formerly "(all $p<0.002$)", one-sided unadjusted.')
CA_T14 = X.clean_tex(r'ClinVar: within-gene AUROC, XGB / PA ($^{*}$BH $q<0.05$, two-sided within-gene permutation test, BH over the three '
                     r'context-only settings and the settings of Table~\ref{tab:predictors_pa} except the fine-tuned channel grid)')
claim('ca-t14-cells', APP, CA_T14, lambda: _ca_ok(CA_T14, lambda: _ca_cells('ctx')),
      'runs/issue-39/clinical-align/inline-cells.csv (tab:rebuttal_nogfp, p = BH q of the nogfp family without DINOv3 ViT-B, 2026-11-18)', 'clinical_inline_cells.py + check_inline_clinical.py',
      kind='pending', note='Table 14: every typed ClinVar cell starred where q < 0.05; formerly an unadjusted two-sided p "where shown".')


def _ca_ctx():
    c = [r for r in _ca_inline('tab:rebuttal_nogfp') if r['row'].endswith('Context only')]
    x, p = [float(r['value']) for r in c if r['task'] == 'xgb'], [float(r['value']) for r in c if r['task'] == 'pa']
    ns = 'none significant' if all(float(r['p']) >= 0.05 for r in c) else 'NOT all n.s.'
    return f'within-gene ClinVar AUROC {rng(x, 2)} under XGB and {rng(p, 2)} under PA, {ns}'


claim('ca-ctx-ns', APP, 'within-gene ClinVar AUROC 0.56--0.60 under XGB and 0.49--0.55 under PA, none significant', _ca_ctx,
      'runs/issue-39/clinical-align/inline-cells.csv (tab:rebuttal_nogfp, Context only, BH q of the nogfp family)', 'clinical_inline_cells.py')


def _ca_fig7():
    """Fig. 7 daggers: the levels of the paper's figure data (within_q) equal those of the main-family q_w."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'items'))
    import paper_style as style
    bad, n = [], 0
    for task in ('xgb', 'pa'):
        for r in D.rows(D.PAPER / f'figures/rebuttal_v2/clinical-{task}-data.csv'):
            k = ('main', task, 'clinvar', r['representation'], r['channel'])
            if k in _cw():
                n += 1
                a, b = style.stars(float(r['within_q'])), style.stars(float(_cw()[k]['q_w']))
                if a != b:
                    bad.append(f"{task} {r['representation']}/{r['channel']}: {a or '-'} -> {b or '-'}")
    return n, sorted(set(bad))


claim('ca-fig7', 'sections/figure_pb_split.tex', 'daggers mark within-gene permutation tests', lambda: _ca_ok('daggers mark within-gene permutation tests', _ca_fig7),
      CA_SRC + ' q_w vs figures/rebuttal_v2/clinical-{xgb,pa}-data.csv within_q', 'build_allsettings_figures.py',
      note='Dagger family moved to all scored settings (26 XGB, 23 PA); no dagger changes.')


def _ca_res_gb():
    from scipy.stats import kendalltau
    img_ = [r for k, r in _cw().items() if k[:3] == ('main', 'xgb', 'clinvar') and k[3] not in CA_BASE]
    m = [float(r['m']) for r in img_]
    sig = sum(float(r['q_m']) < 0.05 for r in img_)
    s = 'every image setting significant' if sig == len(img_) else f'{sig} of {len(img_)} image settings significant'
    tau = kendalltau([float(r['w']) for r in img_], m)[0]
    return (f'(within-gene ClinVar AUROC {rng(m, 2)}, {s}) but reorders the settings (Kendall $ ={tau:.2f}$ between the two weightings)')


# ca-res-gb retired 2026-11-18 (user decision): no equal-weighting sentence in section 4.2; A.4.1 carries 0.71--0.83 (ca-a52-gb). _ca_res_gb is kept for reference.

# ------------------------------------------------------------------ A.5.7 protein-channel attribution of hits (6-5): data source
# figures/rebuttal_v2/channel-attribution-data.csv (build_paper_items.py item "channel-attribution"; the figure was dropped at 43f9784,
# the CSV stays in the manifest as the paragraph's data source)
CHA_SRC, CHA_GEN = 'figures/rebuttal_v2/channel-attribution-data.csv (XGB, Sidak, all available variants)', 'build_paper_items.py channel-attribution'


@lru_cache(None)
def _cha():
    return D.rows(D.PAPER / 'figures/rebuttal_v2/channel-attribution-data.csv')


def _cha_row(table, pair, group=None, family=None):
    return next(r for r in _cha() if r['task'] == 'xgb' and r['table'] == table and r['pair'] == pair
                and (group is None or r['group'] == group) and (family is None or r['family'] == family))


def _cha_pct(group, family):   # gain-shares rows (CellProfiler XGB classifier importance) carry no task / pair
    r = next(r for r in _cha() if r['table'] == 'gain-shares' and r['group'] == group and r['family'] == family)
    return f"{round(100 * float(r['mean_share']))}%"


def _cha_p(p):
    p = float(p)
    return '$p<0.001$' if p < 0.001 else f'$p={p:.2f}$'


claim('cha-open', APP, 'versions of CellProfiler and MorphEM (all 980 variants)',
      lambda: f"versions of CellProfiler and MorphEM (all {irng([float(_cha_row('overlap', p)['n']) for p in ('cellprofiler', 'vit')])} variants)", CHA_SRC + ' overlap n', CHA_GEN)
claim('cha-cp', APP, 'CellProfiler: 196 variants are hits with both, 23 with GFP only and 171 with ALL only',
      lambda: (lambda r: f"CellProfiler: {int(float(r['n_both']))} variants are hits with both, {int(float(r['n_gfp_only']))} with GFP only and {int(float(r['n_all_only']))} with ALL only")(_cha_row('overlap', 'cellprofiler')),
      CHA_SRC + ' overlap n_both / n_gfp_only / n_all_only', CHA_GEN)
claim('cha-shares', APP, 'The ALL-only hits draw 22% of their classifier importance from GFP features (57% for shared hits), 42% from DNA and 32% from non-GFP intensity, a profile close to that of non-hits (GFP 15%)',
      lambda: (f"The ALL-only hits draw {_cha_pct('all_only', 'GFP')} of their classifier importance from GFP features ({_cha_pct('both', 'GFP')} for shared hits), "
               f"{_cha_pct('all_only', 'DNA')} from DNA and {_cha_pct('all_only', 'nonGFP_intensity')} from non-GFP intensity, a profile close to that of non-hits (GFP {_cha_pct('neither', 'GFP')})"),
      CHA_SRC + ' gain-shares mean_share (CellProfiler)', CHA_GEN)
claim('cha-expert', APP, 'All 8 expert positives that CellProfiler detects are found by both versions',
      lambda: (lambda b, g, a: f"All {b} expert positives that CellProfiler detects are found by both versions" if g == a == 0 else f'NOT SUPPORTED: both {b}, GFP-only {g}, ALL-only {a}')(
          *[int(float(_cha_row('enrichment', 'cellprofiler', grp)['L0_author_positives'])) for grp in ('both', 'gfp_only', 'all_only')]),
      CHA_SRC + ' enrichment L0_author_positives (CellProfiler)', CHA_GEN)
claim('cha-me', APP, 'only 6 of its 183 ALL hits are not GFP hits, and all 9 expert positives are found by both versions',
      lambda: (lambda o, n, b: f"only {o} of its {n} ALL hits are not GFP hits, and all {b} expert positives are found by both versions")(
          int(float(_cha_row('overlap', 'vit')['n_all_only'])), int(float(_cha_row('overlap', 'vit')['n_all_hits'])),
          int(float(_cha_row('enrichment', 'vit', 'both')['L0_author_positives']))),
      CHA_SRC + ' overlap (MorphEM) and enrichment L0_author_positives', CHA_GEN)
claim('cha-or', APP, "MorphEM's GFP-only hits are 95% ClinVar pathogenic or likely pathogenic (within-gene odds ratio 42, $p<0.001$), against a weak, non-significant enrichment for CellProfiler's ALL-only hits (odds ratio 2.1, $p=0.05$)",
      lambda: (lambda m, c: f"MorphEM's GFP-only hits are {round(100 * float(m['plp_share']))}% ClinVar pathogenic or likely pathogenic (within-gene odds ratio {round(float(m['within_MH_OR']))}, {_cha_p(m['within_perm_p_greater'])}), "
               f"against a weak, non-significant enrichment for CellProfiler's ALL-only hits (odds ratio {float(c['within_MH_OR']):.1f}, {_cha_p(c['within_perm_p_greater'])})")(
          _cha_row('enrichment', 'vit', 'gfp_only'), _cha_row('enrichment', 'cellprofiler', 'all_only')),
      CHA_SRC + ' enrichment plp_share, within_MH_OR, within_perm_p_greater (one-sided within-gene permutation, unadjusted: hit-call test)', CHA_GEN)

# ---- A.5.1 evidence prose (13cab97; replaces tab:rebuttal_evidence)
A51 = '6-5_rebuttal_appendix.tex'

claim('a51-ctrl', A51, 'call 3.6--4.2% of control comparisons hits',
      lambda: f"call {rng([100 * v for v in _ctrl('xgb')], 1)}% of control comparisons hits",
      'table1.csv xgb_control_hit_rate, image settings (21, incl. the fine-tuned channel grid); all settings 3.0-4.2 (well-level cell count 3.0)', G28,
      note='A.5.1, biological evidence; XGBoost control hit rate (image settings, as A.3.3).')
claim('a51-cellcount', A51, 'the cell-count baseline agrees with ClinVar and the expert calls near chance (within-gene AUROC 0.52 and expert AUROC 0.51',
      lambda: (f"the cell-count baseline agrees with ClinVar and the expert calls near chance (within-gene AUROC {f(_wx('cell_count', 'SITE'), 2)} "
               f"and expert AUROC {f(PA_()['Cell count (site)']['xgb_auroc'], 2)}"),
      AEV + ': cell count (site) = hits-screening ClinVar weighted; Table 1 expert AUROC (site)', AEVG,
      note='Was "cell-count baselines ... 0.52--0.55" with the well-level count (0.55). Well-level cell count out of the paper since 2026-11-18 (registry.EXCLUDED_SETTINGS).')
claim('a51-24', A51, 'retraining without 24 genes leaves their scores unchanged',
      lambda: f"retraining without {len(D.json_load(D.RUNS / 'issue-3/comparison-v2-final/report.json')['held_out_genes'])} genes leaves their scores unchanged",
      'issue-3 report held_out_genes; differences <= 0.006 AUROC (tab:rebuttal_heldout_t1)', '#3')


def _a51_eight():
    pairs = [(t, r) for t in ('xgb', 'pa') for r in ('vit', 'dino_vits16', 'cellprofiler')]
    n = sum(_wx(r, 'GFP', t) >= _wx(r, 'ALL', t) for t, r in pairs)
    return (f"Protein-only features agree with ClinVar at least as well as all-channel features in {'all ' + str(n) if n == len(pairs) else f'{n} of {len(pairs)}'} comparisons "
            f"(MorphEM, DINOv3 ViT-S and CellProfiler, under XGBoost and PA, e.g.\\ MorphEM {f(_wx('vit', 'GFP'), 2)} vs {f(_wx('vit', 'ALL'), 2)}")


claim('a51-eight', A51, 'Protein-only features agree with ClinVar at least as well as all-channel features in all 6 comparisons (MorphEM, DINOv3 ViT-S and CellProfiler, under XGBoost and PA, e.g.\\ MorphEM 0.75 vs 0.69',
      _a51_eight, AEV + ' (XGB and PA): GFP vs ALL for MorphEM, DINOv3 ViT-S/B, CellProfiler = Table 4 ClinVar column', AEVG)
claim('a51-2ch', A51, 'agrees better with ClinVar than on all four channels (within-gene AUROC 0.75 vs 0.70',
      lambda: (f"agrees better with ClinVar than on all four channels (within-gene AUROC {rng([_wx('subcell_frozen_bg_vit', 'EMBED'), _wx('subcell_frozen_bg_mae', 'EMBED')], 2)} vs "
               f"{rng([_wx('subcell_frozen_rybg_vit', 'EMBED'), _wx('subcell_frozen_rybg_mae', 'EMBED')], 2)}"),
      AEV + ': frozen SubCell 2ch vs 4ch, ViT and MAE (= hits-screening XGB weighted ClinVar)', AEVG)
claim('a51-expert', A51, 'Every image representation detects 8--9 of the 9 expert-called mislocalizations',
      lambda: _called_every().replace('detects ', 'Every image representation detects ').replace('mislocalized variants', 'expert-called mislocalizations'),
      'tab:rebuttal_v1_v2 Called (Sidak), all 21 image settings', 'build_table_38.py')
claim('a51-21', A51, 'Across the 19 image settings', lambda: f'Across the {len(img(PA_()))} image settings', 'image settings of Table 1 (all)', T1PROF)
claim('a51-rho', A51, X.clean_tex('under PA (Spearman $\\rho$ 0.54--0.75), though not under XGBoost (0.14--0.37)'),
      lambda: X.clean_tex(f"under PA (Spearman $\\rho$ {rng([corr(k) for k in ('pa:hpa~expert', 'pa:hpa~clinvar', 'pa:hpa~blinded')], 2)}), though not under XGBoost "
               f"({rng([corr(k) for k in ('xgb:hpa~expert', 'xgb:hpa~clinvar', 'xgb:hpa~blinded')], 2)})"),
      'axis_correlations.py: 19 image settings (2026-11-18: DINOv3 ViT-B out of the paper, registry.EXCLUDED_SETTINGS), HPA mean mAP_norm vs expert AUROC, within-gene ClinVar (pair-weighted), blinded majority-of-three AUROC',
      'scripts/paper_build/axis_correlations.py')
claim('a51-int8', A51, 'protein intensity alone detects 8 of the 9 expert positives',
      lambda: f"protein intensity alone detects {_v1v2_called()['Intensity GFP']} of the 9 expert positives", 'tab:rebuttal_v1_v2 Called (Sidak), Intensity GFP', 'build_table_38.py')

# hit-type shares: tax() (issue-35 taxonomy, first rater, 159 rated held-out pairs) over LEARNED7, the seven learned settings


def _a51_share():
    word = lambda v: 'two thirds' if abs(v - 2 / 3) < 0.03 else 'three fifths' if abs(v - 0.6) < 0.03 else f'{100 * v:.0f}%'  # noqa: E731
    share = lambda t: tax_maj(t)['C1'] + tax_maj(t)['C2']   # clear relocalization + survives GFP-intensity matching  # noqa: E731
    return f"about {word(share('xgb'))} of the hits under XGBoost and {word(share('pa'))} under PA are clear relocalizations or protein-channel changes not explained by brightness"


claim('a51-share', A51, 'about two thirds of the hits under XGBoost and three fifths under PA are clear relocalizations or protein-channel changes not explained by brightness',
      _a51_share, 'runs/issue-39/blinded-3rater/taxonomy/taxonomy-majority-summary.json (majority of three, 162 held-out variants, 7 learned settings): XGB 258/394 = 65%, PA 168/270 = 62%', 'taxonomy_majority.py')


# ---- A.4.1 hit calling (6-4, edc7dc3): quantile wording, PA control-rate explanation, strict rule
def _sidak_q_words():
    q = 0.95 ** 0.5
    return f"the $0.95^{{1/k}}$ quantile (the {100 * q:.1f}th percentile for $k=2$)"


claim('sup-sidak-q', SUP, X.clean_tex(r'the $0.95^{1/k}$ quantile (the 97.5th percentile for $k=2$)'), lambda: X.clean_tex(_sidak_q_words()),
      'any_rule.sidak_percentile: (1 - 0.05)^(1/k) = 0.9747 for k = 2; k = batches scored per allele (2 for 891/980 XGB, 911/993 PA)',
      'src/prot_loc_benchmark/benchmark/hits.py')


@lru_cache(None)
def _pa_ctrl_batches():
    """PA control units per batch and the number strictly above the native (linear) Sidak k=2 threshold (per_batch_n.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'items'))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
    import polars as pl
    import registry as R
    from prot_loc_benchmark.benchmark import calibration as cal
    from prot_loc_benchmark.config import BIOREP_PAIRS
    s = R.BY_KEY[('vit', 'GFP')]
    frames = []
    for b in [b for pair in BIOREP_PAIRS.values() for b in pair]:
        f = pl.read_parquet(s.score_dir('pa', b) / 'controls.parquet')
        frames.append(f.filter(pl.col('channel') == 'GFP').with_columns(representation=pl.lit('vit'), channel=pl.lit('GFP'), batch=pl.lit(b)))
    u = cal.control_units(frames, 'pa', BIOREP_PAIRS)
    out = []
    for _, g in u.group_by('batch'):
        th = g['score'].quantile(0.95 ** 0.5, 'linear')
        out.append((g.height, int((g['score'] > th).sum())))
    return out


def _pa_ctrl_sentence():
    nb = _pa_ctrl_batches()
    rates = [float(r['rate']) for r in D.rows(Path(__file__).resolve().parents[1] / 'reference/evidence/issue-39/sidak-control-rates/sidak-control-rates.csv')
             if r['task'] == 'pa']
    over = sum(r > 0.05 for r in rates)
    most = 'most' if over > len(rates) / 2 else f'{over} of {len(rates)}'
    above = sorted({a for _, a in nb})
    words = {1: 'one', 2: 'two'}
    return (f"With only {irng([n for n, _ in nb])} controls per batch, {' or '.join(words.get(a, str(a)) for a in above)} always lie above the "
            f"{100 * 0.95 ** 0.5:.1f}th percentile, so PA exceeds the nominal 5\\% for {most} settings")


claim('sup-pa-ctrl', SUP, 'With only 24--72 controls per batch, one or two always lie above the 97.5th percentile, so PA exceeds the nominal 5\\% for most settings',
      _pa_ctrl_sentence, 'evidence/issue-39/sidak-control-rates: per-batch PA control units (24, 24, 44, 47, 64, 72; per_batch_n.py) and units above '
      'the linear Sidak k=2 threshold (1-2); 16 of 19 PA settings above 5% (sidak-control-rates.csv)', 'sidak_control_rates.py, per_batch_n.py')


def _strict_p95():
    rj = D.json_load(D.RUNS / 'issue-28/reports/main/xgb/report.json')
    pol = rj['details']['any_rule_policy']
    ok = 'complete_pair_all keeps the producer p95' in pol
    return X.clean_tex(r'batch-specific under the 95\textsuperscript{th}-percentile control-null calibration') if ok else f'NOT SUPPORTED: {pol}'


claim('sup-strict-p95', SUP, X.clean_tex(r'batch-specific under the 95\textsuperscript{th}-percentile control-null calibration'), _strict_p95,
      'issue-28 reports report.json any_rule_policy: complete_pair_all (strict both-batch rule) keeps the producer p95', 'any_rule / hits.py')


# ---- PA control calibration (A.3.3 paragraph and Fig. 4 caption, co-author's edits, paper 67dfecc). Checked against the code:
# src/prot_loc_benchmark/workflows/phenotypic_activity.py _enumerate_loo_groups (>= min_cells cells per allele x plate map x well
# position x control type, summed over every plate of the batch; >= 3 positions), _build_pseudo_loo_pool (one position vs the other
# positions of the same allele), _compute_control_null (test_split t4) and the T4-supported query mask before mean_average_precision;
# min_cells = config.MIN_CELL_COUNT. Applies to every PA setting and all six batches (scores/pa/<rep>/<ch>/<batch>/controls.parquet).
_PA_SRC = Path(__file__).resolve().parents[2] / 'src/prot_loc_benchmark'


def _pa_ctrl():
    cfg = (_PA_SRC / 'config.py').read_text()
    code = (_PA_SRC / 'workflows/phenotypic_activity.py').read_text()
    n_cells = int(re.search(r'^MIN_CELL_COUNT = (\d+)', cfg, re.M).group(1))
    n_pos = int(re.search(r'if len\(wells\) >= (\d+):', code).group(1))
    t4 = 'query_mask &= pool["Metadata_Plate"].str.endswith("T4")' in code and 'query_mask &= supported' in code
    return n_cells, n_pos, t4


_NUM = {3: 'three', 4: 'four', 2: 'two'}
claim('a3-pa-ctrl', '6-3_evaluation_supp.tex',
      'we retain negative- and positive-control alleles with at least three eligible well positions on the same plate map. A well position is eligible when it contains at least 50 cells pooled across the technical-replicate plates within the batch',
      lambda: (lambda c: f"we retain negative- and positive-control alleles with at least {_NUM.get(c[1], c[1])} eligible well positions on the same plate map. "
                         f"A well position is eligible when it contains at least {c[0]} cells pooled across the technical-replicate plates within the batch")(_pa_ctrl()),
      'phenotypic_activity.py _enumerate_loo_groups (len(wells) >= 3, n >= min_cells over all plates of the batch), config.MIN_CELL_COUNT', 'phenotypic_activity.py')
claim('a3-pa-ctrl-t4', '6-3_evaluation_supp.tex', 'the resulting score is averaged over its supported T4 queries',
      lambda: 'the resulting score is averaged over its supported T4 queries' if _pa_ctrl()[2] else 'NOT SUPPORTED: T4 query mask not found',
      'phenotypic_activity.py: query_mask = T4 plates & supported, then mean_average_precision per pseudo-variant', 'phenotypic_activity.py')
claim('cap-pa-ctrl', SUP, 'Each eligible position contains at least 50 cells pooled across the technical-replicate plates within the batch',
      lambda: f'Each eligible position contains at least {_pa_ctrl()[0]} cells pooled across the technical-replicate plates within the batch',
      'config.MIN_CELL_COUNT (Fig. 4 caption)', 'phenotypic_activity.py')


# ---- Fig. fig:rebuttal_paired_cells caption, per-cell display (user choice 2026-11-18). The caption text was sent to -26, so
# these claims stay pending until their push.
PCF = D.RUNS / 'issue-39/paired-cells-percell-final/run'
PCFG = 'scripts/paper_build/generators/paired_cells_paper.sh (33_paired_cell_panels.py --paper-display shared percell --percell-floor-factor 2.5)'


def _pc_ratio():
    return {r['allele']: float(r['ratio_var_ref']) for r in D.rows(PCF / 'paired-cells-paper-gfp-ratio.csv')}


def _pc_floor():
    rows_ = D.rows(PCF / 'paired-cells-paper-crops.csv')
    return sum(r['floored'] in ('true', 'True') for r in rows_), len(rows_)


claim('app-pc-floor', APP, 'Crops whose 99.5th percentile is below 2.5 times the background of their allele (the 1st percentile of all displayed pixels of that allele) keep the shared window of that allele (6 of 216 crops)',
      lambda: ('Crops whose 99.5th percentile is below {:g} times the background of their allele (the 1st percentile of all displayed pixels of that allele) '
               'keep the shared window of that allele ({} of {} crops)').format(D.json_load(PCF / 'manifest.json')['paper_display']['percell_floor_factor'], *_pc_floor()),
      str(PCF) + '/paired-cells-paper-crops.csv floored; manifest.json paper_display', PCFG, kind='pending')
claim('app-pc-ratio', APP, 'variant to reference mean GFP 0.20 to 0.66 over the T4 test cells of the shown batches, for example RP2 C86Y 0.20, PMP22 L80P 0.52 and NR0B1 N440I 0.66',
      lambda: (lambda r: f"variant to reference mean GFP {f(min(r.values()), 2)} to {f(max(r.values()), 2)} over the T4 test cells of the shown batches, for example "
                         f"RP2 C86Y {f(r['RP2_Cys86Tyr'], 2)}, PMP22 L80P {f(r['PMP22_Leu80Pro'], 2)} and NR0B1 N440I {f(r['NR0B1_Asn440Ile'], 2)}")(_pc_ratio()),
      str(PCF) + '/paired-cells-paper-gfp-ratio.csv ratio_var_ref (whole-crop mean GFP, all joined T4 test cells of the displayed batches, pooled)', PCFG, kind='pending')


# ---- Response letter of 2026-11-18 (letter-check/Response_2026-11-18.md, sha256 e3c1894541da; copy in evidence/issue-39/letter-check).
# The let-* claims above are anchored to rebuttal/RESPONSE_LETTER.md. This block re-anchors them to the wording of the new letter: each
# claim takes its values from the source of the let-* or paper claim named in its note (all ok at rebuttal-revision@7eb79dd).
L18 = str(Path(__file__).resolve().parents[1] / 'reference/evidence/issue-39/letter-check/Response_2026-11-18-e3c1894541da.md')
_EX = {}


def _ex(cid):
    if cid not in _EX:
        _EX[cid] = C[[c.id for c in C].index(cid)].expect()
    return _EX[cid]


def _g(cid, pat, i=1):
    return re.search(pat, _ex(cid)).group(i)


def _n162():
    return f"{int(float(D.heldout_profile()[0]['n']))}", f"{len(D.json_load(D.RUNS / 'issue-3/comparison-v2-final/report.json')['held_out_genes'])}"


def _cyto43():
    a, b = re.search(r'\(([\d.]+) vs ([\d.]+), paired', _ex('app-ho-cyto43')).groups()
    return f'Cytoself {a} against {b}'


def _l18_expert():
    p, ims = PA_(), img(PA_())
    return (f"Every image representation detects {irng([expert_field('xgb', s, 'called') for s in ims], E)} of the 9 positives, and the imaging phenotype score "
            f"derived from each representation clearly separates the mislocalized vs unchanged variants (XGBoost AUROC {rng(col(p, ims, 'xgb_auroc'), 2, E)}, average precision "
            f"{rng(col(p, ims, 'xgb_ap'), 2, E)} against {9 / 64:.2f} by chance). The precision of the hit calls is {rng([expert_field('xgb', s, 'precision') for s in ims], 2, E)}")


def _l18_blind():
    x = ho('xgb')
    return (f"learned scores reached AUROC {rng([float(r['human_auc']) for r in x], 2, E)} under XGBoost, and the hit calls recovered "
            f"{irng([100 * float(r['recall']) for r in x], E)}% of them at precision {rng([float(r['precision']) for r in x], 2, E)}")


def _l18_rho():
    pa = rng([corr(k) for k in ('pa:hpa~expert', 'pa:hpa~clinvar', 'pa:hpa~blinded')], 2, E)
    xg = rng([corr(k) for k in ('xgb:hpa~expert', 'xgb:hpa~clinvar', 'xgb:hpa~blinded')], 2, E)
    return f'(Spearman ρ = {pa}, a moderate correlation), but not under supervised scoring (ρ = {xg})'


def _l18_within(q):
    return q if _ex('dis-boot') == '(AUROC within 0.1' else 'NOT within 0.10 (see dis-boot)'


claim('l18-89', L18, 'every image representation recovers 8–9 of the 9 mislocalizations',
      lambda: f"every image representation recovers {_g('let-xgb-expert', r'detects (\S+) of the 9')} of the 9 mislocalizations", 'supp-lacoste.csv TP (as let-xgb-expert)', T1PROF)
claim('l18-162', L18, 'on 162 variants across 24 genes held out', lambda: 'on {} variants across {} genes held out'.format(*_n162()), 'heldout-profile n; issue-3 report held_out_genes (as dis-162)', '#3, #34')
claim('l18-blind-gen', L18, 'their visual annotations (AUROC 0.91–0.94)', lambda: f"their visual annotations (AUROC {_g('let-blinded2', r'AUROC (\S+) under XGBoost')})", M3, M3G)
claim('l18-19a', L18, 'from all 19 image representations agree', lambda: f'from all {len(img(PA_()))} image representations agree', 'image settings in Table 1 (all)', T1PROF)
claim('l18-within', L18, 'to a similar degree (within 0.10 AUROC)', lambda: _l18_within('to a similar degree (within 0.10 AUROC)'),
      'Table 1 expert AUROC and Tables 2/7 ClinVar AUROC, image settings (as dis-boot, Discussion "AUROC within 0.1")', T1PROF)
claim('l18-tracks', L18, 'generalization to unseen proteins (24 genes and 162 variants held out', lambda: 'generalization to unseen proteins ({1} genes and {0} variants held out'.format(*_n162()), 'as dis-162', '#3, #34')
claim('l18-24', L18, 'Models retrained without the 24 held-out genes', lambda: 'Models retrained without the {1} held-out genes'.format(*_n162()), 'as dis-162', '#3, #34')
claim('l18-ctrl-gen', L18, 'near the nominal 5% level (3.6–4.2% under XGBoost, 3.8–7.6% under retrieval)',
      lambda: f"near the nominal 5% level ({_g('let-ctrl', r'are (\S+)% under XGBoost')}% under XGBoost, {_g('let-ctrl', r'\((\S+)% under retrieval')}% under retrieval)", 'table1.csv {xgb,pa}_control_hit_rate (as let-ctrl)', G28)
claim('l18-ctx', L18, '(within-gene ClinVar AUROC 0.56–0.60), call at most 1 of the 9 expert positives',
      lambda: f"(within-gene ClinVar AUROC {_g('ca-ctx-ns', r'AUROC (\S+) under XGB').replace('--', E)}), call at most 1 of the 9 expert positives", 'Table 13 context-only rows (as ca-ctx-ns), at most 1 of 9 (C13)', '#29')
claim('l18-6of6', L18, 'in clinical agreement in 6 of 6 comparisons (Appendix A.5.1, Table 7)',
      lambda: 'in clinical agreement in 6 of 6 comparisons (Appendix A.5.1, Table 7)' if 'all 6 comparisons' in _ex('a51-eight') else 'see a51-eight: ' + _ex('a51-eight'),
      'A.5.1 "all 6 comparisons" (a51-eight), Table 7 = tab:predictors_pa at 7eb79dd', '#29')
claim('l18-lac', L18, 'for the 64 variants that both studies imaged: 9 mislocalized and 55 not',
      lambda: f"for the {lac('xgb')['SC ft/ViT']['n']} variants that both studies imaged: {lac('xgb')['SC ft/ViT']['n_pos']} mislocalized and {lac('xgb')['SC ft/ViT']['n_neg']} not", 'supp-lacoste.csv n, n_pos, n_neg', G28)
claim('l18-expert', L18, 'Every image representation detects 8–9 of the 9 positives, and the imaging phenotype score derived from each representation clearly separates the mislocalized vs unchanged variants (XGBoost AUROC 0.83–0.92, average precision 0.38–0.73 against 0.14 by chance). The precision of the hit calls is 0.22–0.33',
      _l18_expert, 'Table 1 (corrected 2aa56ea layout) Expert AUROC/AP, supp-lacoste.csv TP and precision (as let-xgb-expert, let-prec)', T1PROF)
claim('l18-blind-n', L18, 'for all 162 variants of 24 held-out genes', lambda: 'for all {} variants of {} held-out genes'.format(*_n162()), 'as dis-162', '#3, #34')
claim('l18-blind', L18, 'learned scores reached AUROC 0.91–0.94 under XGBoost, and the hit calls recovered 78–93% of them at precision 0.32–0.66', _l18_blind,
      M3 + ' (released adapted + frozen models, majority of three raters; as app-maj3-auc, app-blind-prec)', M3G)
claim('l18-same4', L18, '(gene-balanced AUROC 0.784, against 0.808 fine-tuned)',
      lambda: f"(gene-balanced AUROC {_g('let-same4', r'frozen four-channel ([\d.]+)')}, against {_g('let-same4', r'fine-tuned ([\d.]+)')} fine-tuned)", 'Table 12 (as let-same4)', '#33/#37')
claim('l18-ho-n1', L18, 'withholding all cells from 24 genes (162 variants), and their', lambda: 'withholding all cells from {1} genes ({0} variants), and their'.format(*_n162()), 'as dis-162', '#3, #34')
claim('l18-boot', L18, 'because they agree with the labels within 0.06 AUROC (Table 7)',
      lambda: f"because they agree with the labels within {_g('res-boot-xgb', r'within a ([\d.]+) AUROC')} AUROC (Table 7)", 'table2auc-xgb-all.tex best minus worst 0.064 (as res-boot-xgb), Table 7 = tab:predictors_boot', 'clinvar_wg.py')
claim('l18-gb', L18, 'gene-balanced within-gene ClinVar AUROC is 0.71–0.83 for the image settings against 0.47–0.62 for trivial baselines',
      lambda: (f"gene-balanced within-gene ClinVar AUROC is {_g('ca-a52-gb', r'AUROC (\S+) for the image').replace('--', E)} for the image settings against "
               f"{_g('ca-a52-gb', r'lower \((\S+)\)').replace('--', E)} for trivial baselines"), 'clinvar-wg.csv gene-balanced m (as ca-a52-gb, A.4.1)', 'clinvar_wg.py')
claim('l18-split', L18, 'a fixed split of 24 genes and their 162 variants', lambda: 'a fixed split of {1} genes and their {0} variants'.format(*_n162()), 'as dis-162', '#3, #34')
claim('l18-19b', L18, 'all 19 image representations agree with expert, clinical and sequence-based labels within 0.10 AUROC (Tables 1, 2 and 7)',
      lambda: _l18_within(f'all {len(img(PA_()))} image representations agree with expert, clinical and sequence-based labels within 0.10 AUROC (Tables 1, 2 and 7)'), 'as l18-within', T1PROF)
claim('l18-19c', L18, 'across tasks for the 19 image settings', lambda: f'across tasks for the {corr_n()} image settings', 'axis_correlations.py n', 'axis_correlations.py')
claim('l18-rho', L18, '(Spearman ρ = 0.54–0.75, a moderate correlation), but not under supervised scoring (ρ = 0.14–0.37)', _l18_rho,
      'axis_correlations.py majority3, noViTB (as a51-rho)', 'axis_correlations.py')
claim('l18-ho-sdck', L18, '(fine-tuned SubCell ViT 0.796 against 0.799, MAE 0.791 against 0.794, Cytoself 0.724 against 0.731)',
      lambda: (f"(fine-tuned SubCell ViT {f(hs('SubCell ViT fine-tuned', 'retrained without held-out genes'), 3)} against {_g('let-ho-tab-SubCell ViT fine-tuned', r'\| ([\d.]+) \(released\)')}, "
               f"MAE {f(hs('SubCell MAE fine-tuned', 'retrained without held-out genes'), 3)} against {_g('let-ho-tab-SubCell MAE fine-tuned', r'\| ([\d.]+) \(released\)')}, {_cyto43()})"),
      HS + '; Cytoself = seed-43 retrain, Table 10 held-out column (as app-ho-cyto43)', HSG, note='Cytoself 0.724 vs 0.731 is the seed-42 retrain, removed from the paper.')
claim('l18-ho-n2', L18, 'withholding all cells from 24 genes (162 variants), chosen', lambda: 'withholding all cells from {1} genes ({0} variants), chosen'.format(*_n162()), 'as dis-162', '#3, #34')
claim('l18-ho-az', L18, '(fine-tuned SubCell ViT 0.796 against 0.799, Cytoself 0.724 against 0.731)',
      lambda: f"(fine-tuned SubCell ViT {f(hs('SubCell ViT fine-tuned', 'retrained without held-out genes'), 3)} against {_g('let-ho-tab-SubCell ViT fine-tuned', r'\| ([\d.]+) \(released\)')}, {_cyto43()})",
      HS + '; Cytoself as app-ho-cyto43', HSG, note='Cytoself 0.724 vs 0.731 is the seed-42 retrain, removed from the paper.')
claim('l18-ho-n3', L18, 'all cells from 162 protein variants across 24 genes', lambda: 'all cells from {} protein variants across {} genes'.format(*_n162()), 'as dis-162', '#3, #34')
claim('l18-36', L18, 'changes its XGBoost AUROC by only +0.004 to +0.008, and CellProfiler-GFP stays ahead by 0.038',
      lambda: f"changes its XGBoost AUROC by only {_g('let-36a', r'by (\S+) \(ViT\)')} to {_g('let-36a', r'and (\S+) \(MAE\)')}, and CellProfiler-GFP stays ahead by 0.038",
      'runs/issue-36 (as let-36a); +0.038 = A.5.6 "+0.038 [+0.026, +0.051]" (number audit ok)', '#36')
claim('l18-cpint', L18, 'lowers its AUROC from 0.768 to 0.736',
      lambda: f"lowers its AUROC from {f(float(_t3r('CellProfiler ALL', 'unmatched')['xgb_score_gene_macro']), 3)} to {f(float(_t3('CellProfiler ALL, no intensity')['xgb_score_gene_macro']), 3)}",
      'supp-track3.csv xgb_score_gene_macro (Table 14)', '#28 track 3')
claim('l18-topk', L18, 'The top 10–50 CellProfiler-GFP features raise its retrieval score from 0.106 to 0.30–0.31',
      lambda: f"The top 10–50 CellProfiler-GFP features raise its retrieval score from {_g('aud-topk2', r'from ([\d.]+) to')} to {_g('aud-topk2', r'to ([\d.]+--[\d.]+)').replace('--', E)}",
      'as aud-topk2 (section 4.1)', 'topk_summary.py')
claim('l18-topk20', L18, 'compare with 20 random feature subsets of the same size', None, 'topk-summary.csv n_random (as let-topk20)', 'topk.py', 'constant')
claim('l18-lenient', L18, '8–10% of control comparisons were called hits under XGBoost (5–13% under retrieval)',
      lambda: f"{_g('let-lenient-ctrl', r'called (\S+)% of')}% of control comparisons were called hits under XGBoost ({_g('let-lenient-ctrl', r'\((\S+)% under retrieval')}% under retrieval)",
      'issue-38 submitted-vs-revised.csv ctrl_sub, image settings (as let-lenient-ctrl)', '#38 compare_rules.py',
      note='Image settings. A.4.2 states 6--10% (XGB), which includes the trivial baselines.')
claim('l18-ctrl', L18, 'Control hit rates are now 3.6–4.2% under XGBoost and 3.8–7.6% under retrieval',
      lambda: f"Control hit rates are now {_g('let-ctrl', r'are (\S+)% under XGBoost')}% under XGBoost and {_g('let-ctrl', r'\((\S+)% under retrieval')}% under retrieval", 'as let-ctrl', G28)
claim('l18-kendall', L18, '(Kendall τ = 0.94 under XGBoost and 0.89 under retrieval for the nine submitted settings)', None,
      'A.4.2 "0.94 under XGBoost and 0.89 under PA for the nine settings" (number audit ok; sup-kendall note)', 'setting_count_stats.py', 'constant')
claim('l18-strict', L18, 'CellProfiler-ALL drops to 18% (Table 6)',
      lambda: f"CellProfiler-ALL drops to {_g('let-strict', r'drops to (\S+)%')}% (Table 6)", 'supp-strict.csv xgb_hit_rate (as let-strict); Table 6 = tab:rebuttal_v1_v2 strict column 18.5', G28)
claim('l18-rho29', L18, '(|ρ| ≤ 0.29 across 19 settings)',
      lambda: f"(|ρ| ≤ {math.ceil(max(abs(corr(k)) for k in ('xgb:hits~expert', 'xgb:hits~clinvar', 'xgb:hits~hpa')) * 100 - 1e-9) / 100:.2f} across {corr_n()} settings)", 'as sup-rho-hits (A.4.1, user decision: bound 0.26)', 'axis_correlations.py',
      note='0.29 was the 21-setting bound (with DINOv3 ViT-B and well-level cell count).')
claim('l18-disc', L18, 'across all 19 representations (mean AUROC within 0.06)',
      lambda: f"across all {len(img(PA_()))} representations (AUROC within 0.1, Tables 1 and 2)" if _ex('dis-boot') == '(AUROC within 0.1' else 'see dis-boot',
      'Discussion text at 7eb79dd (dis-21, dis-boot): "(AUROC within 0.1, Tables 1 and 2)"', T1PROF, note='The letter quotes the Discussion, so it must match the paper text.')
claim('l18-hpa', L18, '(0.079 against 0.061 for CellProfiler-GFP, a difference of +0.017 [0.000, 0.037])',
      lambda: f"({f(float(HPA()['SC ft/ViT']['mean_display']), 3)} against {f(float(HPA()['CellProfiler GFP']['mean_display']), 3)} for CellProfiler-GFP, a difference of +0.017 [0.000, 0.037])",
      'supp-hpa.csv mean_display (as let-hpa); difference = A.4.9 "+0.017 [0.000, 0.037]" (number audit ok)', G28)
claim('l18-sig', L18, 'Both have 8 of 21 significant locations, but three of',
      lambda: (f"Both have {HPA()['CellProfiler GFP']['significant']} of {HPA()['CellProfiler GFP']['locations']} significant locations, but "
               f"{['zero', 'one', 'two', 'three', 'four'][int(HPA()['CellProfiler GFP']['significant']) - int(HPA()['CellProfiler GFP']['significant_no_sperm'])]} of"
               if HPA()['CellProfiler GFP']['significant'] == HPA()['SC ft/ViT']['significant'] else 'counts differ: ' + HPA()['CellProfiler GFP']['significant'] + ' vs ' + HPA()['SC ft/ViT']['significant']),
      'supp-hpa.csv significant, locations, significant_no_sperm', G28)


# ------------------------------------------------------------------ checking
def norm(s: str) -> str:
    s = s.replace('⟦', '').replace('⟧', '').replace('\\%', '%').replace('~', ' ').replace('{,}', ',')
    return ' '.join(s.split())


LETTER = {'path': None}   # --letter: check the let-* claims against another copy of the response letter


def load(paper: Path, file: str) -> str:
    raw = (LETTER['path'] if file == LET and LETTER['path'] else paper / file).read_text()
    return norm(X.clean_tex(raw) if file.endswith('.tex') else raw)


def check(paper: Path):
    texts = {}
    for c in C:
        if c.file not in texts:
            texts[c.file] = load(paper, c.file)
        t = texts[c.file]
        present = norm(c.quote) in t
        if c.expect is None:
            c.result = 'present' if present else 'QUOTE NOT FOUND'
            continue
        try:
            c.got = norm(c.expect())
        except Exception as e:  # noqa: BLE001
            c.got, c.result = f'error: {e}', 'ERROR'
            if 'issue-34-manual/colleague' in str(e) or 'individual rater answers' in str(e):   # mislocus-paper: input not released
                c.got, c.result = 'needs the individual blinded-rater answers (not released); ok in the reference run', 'PRIVATE INPUT'
            continue
        if not present:
            c.result = 'QUOTE NOT FOUND'
        elif c.got == norm(c.quote):
            c.result = 'ok'
        else:
            c.result = 'MISMATCH'
        if c.kind == 'pending' and c.result in ('MISMATCH', 'QUOTE NOT FOUND'):
            c.result = 'PENDING'
    # coverage: numbers in the text that no claim quote contains
    covered = {}
    for c in C:
        covered.setdefault(c.file, []).append(norm(c.quote))
    uncovered = []
    for r in X.extract(paper):
        tok = norm(r['number']).lstrip('-−–')
        if not any(tok in q for q in covered.get(r['file'], [])):
            uncovered.append(r)
    return uncovered


# ------------------------------------------------------------------ number audit (issue #39): every numeral of every \input .tex
AUDIT_CSV = Path(__file__).resolve().parents[1] / 'reference/evidence/issue-39/number-audit/AUDIT-numbers.csv'
AUDIT = {'rows': [], 'unaudited': [], 'counts': {}}


def audit_check(paper: Path):
    """Every numeral of the live paper text (number_inventory.py: 0-5, 6-1 ... 6-5, the \\input sections/*.tex, generated assets
    excluded) must have an audit row (file, numeral, sentence) in AUDIT-numbers.csv with a status: ok, definition, wrong, outdated
    or unverifiable. Rows whose sentence changed since the audit are reported as not audited."""
    import csv as _csv
    import number_inventory as NI
    if not AUDIT_CSV.is_file():
        return
    def _norm_audit_sent(s: str) -> str:
        s = X.clean_tex(s).replace('⟦', '').replace('⟧', '')
        s = re.sub(r'\\(?:rbaddcolor|protect)\b', '', s)
        s = s.replace('frozen SubCell-portable', 'frozen SubCell').replace('SubCell-portable', 'frozen SubCell')
        s = s.replace('SubCell-embed', 'fine-tuned SubCell')
        return ' '.join(s.split())

    rows = list(_csv.DictReader(open(AUDIT_CSV)))
    key, nkey, byline = {}, {}, {}
    for r in rows:
        key.setdefault((r['file'], r['number'], ' '.join(r['sentence'].split())), r)
        nkey.setdefault((r['file'], r['number'], _norm_audit_sent(r['sentence'])), r)
        byline.setdefault((r['file'], str(r['line']), r['number']), r)   # parts may cut the sentence context differently
    inv = [r for r in NI.inventory(paper) if r['file'] not in ('audit_changes_page.tex', 'preamble.tex')]   # layout preamble & excluded audit page
    counts = {}
    for r in inv:
        a = (key.get((r['file'], r['number'], ' '.join(r['sentence'].split())))
             or nkey.get((r['file'], r['number'], _norm_audit_sent(r['sentence'])))
             or byline.get((r['file'], str(r['line']), r['number'])))
        if a is None:
            AUDIT['unaudited'].append(r)
            continue
        counts[a['status']] = counts.get(a['status'], 0) + 1
        AUDIT['rows'].append(dict(a, line=r['line']))
    AUDIT['counts'] = counts


def markdown(uncovered) -> str:
    kinds = {}
    for c in C:
        kinds.setdefault(c.kind, 0)
        kinds[c.kind] += 1
    res = {}
    for c in C:
        res[c.result] = res.get(c.result, 0) + 1
    L = ['# Key numbers of the revised MisLocus paper and the response letter', '',
         f'Generated by `scripts/paper_build/key_numbers.py` (run `pixi run check-key-numbers`). It reads the current paper files (env MISLOCUS_PAPER, default the live checkout overleaf-iclr-revision; this file: {os.environ.get("MISLOCUS_PAPER_LABEL", "the paper in MISLOCUS_PAPER")})',
         'and the stored outputs under `runs/`. Kinds: **data** = recomputed from the source, **internal** = consistency with another paper table,',
         '**constant** = definition or design constant (presence only), **manual** = mapped, not recomputed.', '',
         f'Claims: {len(C)} ({", ".join(f"{k} {v}" for k, v in sorted(kinds.items()))}). Results: {", ".join(f"{k} {v}" for k, v in sorted(res.items()))}. '
         f'Numbers in the text not covered by any claim: {len(uncovered)}.', '',
         '## Mismatches and missing quotes', '']
    bad = [c for c in C if c.result in ('MISMATCH', 'QUOTE NOT FOUND', 'ERROR')]
    if not bad:
        L.append('None.')
    for c in bad:
        L.append(f'- **{c.id}** ({c.file}, {c.result}): paper `{c.quote}`' + (f' / source gives `{c.got}`' if c.got else '') + (f'. {c.note}' if c.note else ''))
    L += ['', '## Notes on claims that match but deserve a look', '']
    L += [f'- **{c.id}** ({c.file}): {c.note}' for c in C if c.note and c.result not in ('MISMATCH', 'QUOTE NOT FOUND', 'ERROR')]
    L += ['', '## Map', '', '| id | file | kind | quoted | source (file, column) | generator | result |', '|---|---|---|---|---|---|---|']
    for c in C:
        q = c.quote.replace('|', '\\|')
        L.append(f'| {c.id} | {c.file} | {c.kind} | `{q}` | {c.source.replace("|", "/")} | {c.generator} | {c.result} |')
    if AUDIT['rows'] or AUDIT['unaudited']:
        L += ['', '## Number audit (all \\input .tex files)', '',
              f"Numerals in the live text: {len(AUDIT['rows']) + len(AUDIT['unaudited'])}. Audited: {len(AUDIT['rows'])} "
              f"({', '.join(f'{k} {v}' for k, v in sorted(AUDIT['counts'].items()))}). Not audited (new or changed sentence): {len(AUDIT['unaudited'])}. "
              f"Table: `evidence/issue-39/number-audit/AUDIT-numbers.csv`.", '',
              '| file:line | numeral | status | correct value | note |', '|---|---|---|---|---|']
        L += [f"| {a['file']}:{a['line']} | {a['number']} | {a['status']} | {a['correct_value']} | {a['note'][:160].replace('|', '/')} |"
              for a in AUDIT['rows'] if a['status'] in ('wrong', 'outdated', 'unverifiable')]
        L += [f"| {r['file']}:{r['line']} | {r['number']} | NOT AUDITED |  | {r['sentence'][:160].replace('|', '/')} |" for r in AUDIT['unaudited']]
    if uncovered:
        L += ['', '## Numbers not covered by a claim', '', '| file | number | context |', '|---|---|---|']
        L += [f"| {r['file']} | {r['number']} | {r['context'][:160].replace('|', '/')} |" for r in uncovered]
    return '\n'.join(L) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--paper', type=Path, default=D.PAPER)
    ap.add_argument('--md', type=Path)
    ap.add_argument('--letter', type=Path, help=f'response letter to check instead of PAPER/{LET}')
    a = ap.parse_args()
    LETTER['path'] = a.letter
    # mislocus-paper checks the paper only: claims on response letters are left out (letters are not released)
    C[:] = [c for c in C if c.file != LET and 'letter-check' not in str(c.file)]
    uncovered = check(a.paper)
    audit_check(a.paper)
    for c in C:
        if c.result in ('MISMATCH', 'QUOTE NOT FOUND', 'ERROR'):
            print(f'{c.result:16s} {c.id:22s} paper: {c.quote}\n{"":39s}source: {c.got}')
    counts = {}
    for c in C:
        counts[c.result] = counts.get(c.result, 0) + 1
    print('claims', len(C), counts, '| uncovered numbers', len(uncovered))
    if AUDIT['rows'] or AUDIT['unaudited']:
        print('number audit', AUDIT['counts'], '| not audited', len(AUDIT['unaudited']))
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(markdown(uncovered))
    return 1 if any(c.result in ('MISMATCH', 'QUOTE NOT FOUND', 'ERROR') and c.kind in ('data', 'internal') for c in C) else 0


if __name__ == '__main__':
    sys.exit(main())
