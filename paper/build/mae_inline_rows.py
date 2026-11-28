"""LaTeX rows for the inline appendix tables that hold the fine-tuned channel grid (issue #37, MAE arm), in the format
of the ViT rows from #33: held-out table (tab:rebuttal_heldout_t1), held-out HPA (tab:rebuttal_heldout_hpa) and the
channel grid (tab:rebuttal_channel_grid). The ViT rows are rebuilt from the #33 outputs the same way as a check.
Usage: mae_inline_rows.py OUT_DIR   (writes heldout-t1-mae.tex, heldout-hpa-mae.tex, channel-grid-mae.tex, mae-rows.csv,
check-vit.txt)"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import csv
import json
import sys
from pathlib import Path

RUNS = (WORK + 'runs')
ARM = {'ViT': RUNS / 'issue-33/comparison', 'MAE': RUNS / 'issue-37/comparison-mae'}
OUT = Path(sys.argv[1])
CH = {'2ch': 'DNA, GFP', '3ch': 'AGP, DNA, GFP', '4ch': 'AGP, Mito, DNA, GFP'}
WORD = {'2ch': 'two', '3ch': 'three', '4ch': 'four'}


def f3(v):
    return f'{v:.3f}'


def ci(v, c):
    return f'{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]'


def sgn(v):   # text mode, as the paper (4e8a88f)
    s = f'{v:+.3f}'
    return s.replace('-', '\\textminus', 1) if s.startswith('-') else s


def dci(v, c):
    return f'{sgn(v)} [{sgn(c[0])}, {sgn(c[1])}]'


def expert(base, key):
    for r in csv.DictReader(open(base / 'heldout/xgb-label-metrics-heldout.csv')):
        if r['representation'] == key and r['cohort'] == 'any_available' and r['tier'] == 'L0_author':
            return f'{float(r["AUROC"]):.2f} ({int(r["TP"])}/{int(r["n_pos"])})'
    raise KeyError(key)


rows, out17, check = [], [], []
for arm, base in ARM.items():
    gb = json.load(open(base / 'heldout/gene-balanced.json'))['tasks']['xgb']
    fl = json.load(open(base / 'heldout/floored/gene-balanced.json'))['tasks']['pa']
    for ch in ['2ch', '3ch']:
        lines = []
        for key, label in [(f'ho{ch}', f'{WORD[ch].capitalize()} channels, without held-out genes'),
                           (f'fz{ch}', f'Frozen, {WORD[ch]} channels')]:
            p = {s: gb[s]['per_setting'][key] for s in ['all', 'held_out', 'seen']}
            pa = fl['held_out']['per_setting'][key]['score']
            lines.append(f'{label} & {ci(p["all"]["score"], p["all"]["score_ci"])} & '
                         f'{ci(p["held_out"]["score"], p["held_out"]["score_ci"])} & {ci(p["seen"]["score"], p["seen"]["score_ci"])} & '
                         f'{f3(pa)} & {expert(base, key)} \\\\')
            rows.append({'arm': arm, 'channels': ch, 'table': 'heldout_t1', 'setting': key, 'xgb_all': p['all']['score'],
                         'xgb_heldout': p['held_out']['score'], 'xgb_seen': p['seen']['score'], 'pa_heldout_floored': pa,
                         'expert_heldout': expert(base, key)})
        pair = f'ho{ch}:fz{ch}'
        h, s = gb['held_out']['gains'][pair], gb['seen']['gains'][pair]
        did = gb['difference_in_differences'][pair]
        lines.append(f'\\quad Difference vs frozen, {WORD[ch]} channels & & {dci(h["score_difference"], h["score_difference_ci"])} & '
                     f'{dci(s["score_difference"], s["score_difference_ci"])} & & \\\\')
        lines.append(f'\\quad Held-out minus seen & & {dci(did["score_difference"], did["score_difference_ci"])} & & & \\\\')
        (out17 if arm == 'MAE' else check).extend(lines)

# held-out HPA rows: trained on all genes (all-genes table hpa.csv), retrained (hpa_retrained.py), frozen (all-genes)
hpa_all = {r['setting']: r for r in csv.DictReader(open(ARM['MAE'] / 'all-genes/table/hpa.csv'))}
hpa_ret = {r['setting']: r for r in csv.DictReader(open(OUT / 'hpa-retrained.csv'))}


def hcell(r):
    return f'{float(r["mean_display"]):.3f} [{float(r["ci_lo"]):.3f}, {float(r["ci_hi"]):.3f}] ({r["significant"]})'


out18 = []
for ch in ['3ch', '2ch']:
    out18.append(f'SubCell MAE, {WORD[ch]} channels & {hcell(hpa_all[f"fine-tuned {ch} MAE"])} & '
                 f'{hcell(hpa_ret[f"retrained {ch} MAE"])} & {hcell(hpa_all[f"frozen {ch} MAE"])} \\\\')

# channel grid rows (all genes). ClinVar cell (2026-11-18): all available variants, weighted / gene-balanced, $^{*}$ where the two-sided
# within-gene permutation BH q < 0.05, exactly as typed in the paper (clinical_inline_cells.py -> runs/issue-39/clinical-align/inline-cells.csv)
CV = {r['row']: r['cell'] for r in csv.DictReader(open(RUNS / 'issue-39/clinical-align/inline-cells.csv'))
      if r['table'] == 'tab:rebuttal_channel_grid' and r['task'] == 'xgb' and r['cohort'] == 'any_available'}
out19 = ['\\multicolumn{8}{l}{\\textit{SubCell MAE}} \\\\']
std = {r['setting']: r for r in csv.DictReader(open(ARM['MAE'] / 'all-genes/table/standard.csv'))}
for kind in ['fine-tuned', 'frozen']:
    for ch in ['2ch', '3ch', '4ch']:
        name = f'{kind} {ch} MAE' + (' (released s42)' if kind == 'fine-tuned' and ch == '4ch' else '')
        r = std[name]
        h = hpa_all[name]
        cv_key = f'SubCell MAE {"Fine-tuned" if kind == "fine-tuned" else "Frozen"} {CH[ch]}'
        out19.append(f'{"Fine-tuned" if kind == "fine-tuned" else "Frozen"} & {CH[ch]} & '
                     f'{ci(float(r["xgb_score_gb"]), (float(r["xgb_score_gb_lo"]), float(r["xgb_score_gb_hi"])))} & '
                     f'{float(r["pa_score_gb"]):.3f} & {CV[cv_key]} & '
                     f'{float(r["xgb_L0_AUROC"]):.2f} ({int(r["xgb_L0_TP"])}/{int(r["xgb_L0_n_pos"])}) & '
                     f'{float(h["mean_display"]):.3f} ({h["significant"]}) & {round(100 * int(r["xgb_hits"]) / int(r["xgb_n"]))}\\% \\\\')
        rows.append({'arm': 'MAE', 'channels': ch, 'table': 'channel_grid', 'setting': name, 'xgb_all': r['xgb_score_gb'],
                     'pa_all_floored': r['pa_score_gb'], 'clinvar_w': r['xgb_clinvar_within_weighted'],
                     'clinvar_gb': r['xgb_clinvar_within_gene_balanced'], 'hpa': h['mean_display'], 'hits_pooled': int(r['xgb_hits']) / int(r['xgb_n'])})

(OUT / 'heldout-t1-mae.tex').write_text('\\midrule\n\\multicolumn{6}{l}{\\textbf{SubCell MAE, fine-tuned on two (DNA, GFP) or three '
                                         'channels (AGP, DNA, GFP)}} \\\\\n' + '\n'.join(out17) + '\n')
(OUT / 'heldout-hpa-mae.tex').write_text('\n'.join(out18) + '\n')
(OUT / 'channel-grid-mae.tex').write_text('\n'.join(out19) + '\n')
(OUT / 'check-vit.txt').write_text('\n'.join(check) + '\n')
with open(OUT / 'mae-rows.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
    w.writeheader()
    w.writerows(rows)
for n in ['heldout-t1-mae.tex', 'heldout-hpa-mae.tex', 'channel-grid-mae.tex', 'check-vit.txt']:
    print('==', n)
    print((OUT / n).read_text())
