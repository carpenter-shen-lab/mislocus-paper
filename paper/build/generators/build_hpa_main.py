"""Main-text HPA heatmap (Figure 2) with the rows of the main Tables 1 and 2 that have an HPA value (21 rows since 2026-11-18:
all settings except DINOv3 ViT-B, Intensity GFP and the cell counts; 13 rows before).

Same code path as scripts/rebuttal_l/build_paper_items.py::hpa (issue #28), with settings changed:
  * drops DINOv3 ViT-B (ALL, GFP);
  * adds fine-tuned three- and two-channel SubCell ViT (issue #33, all genes, seed 42) after SC ft/MAE;
  * adds fine-tuned three- and two-channel SubCell MAE (issue #37, all genes, seed 42), built on the column order, colour
    limit and CI-panel range of the 18-row list (the gene bootstrap draws are shared, so no other row changes).
The generated figures/rebuttal_v2/hpa.pdf (all settings) is left untouched.

Run with the MisLocus-rebuttal pixi env:
  <worktree>/.pixi/envs/default/bin/python rebuttal/build_hpa_main.py [--check]
--check rebuilds the original setting list and compares the plotted values with hpa-data.csv.
"""
import dataclasses
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from paths import WORK  # noqa: E402  legacy root (paper/paths.py)
# scripts/rebuttal_l of this repository: from generators/ it is ../../rebuttal_l; when the rebuild runs a copy of this script inside its
# mirror tree it passes the committed path in MISLOCUS_REBUTTAL_L.
import os  # noqa: E402
sys.path.insert(0, os.environ.get('MISLOCUS_REBUTTAL_L', str(HERE.parents[1] / 'items')))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import paper_figures as F  # noqa: E402
import registry as R  # noqa: E402
import sys as _sys, pathlib as _pl  # paper/paths.py: legacy roots and the build folder
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2]))
from paths import WORK as _WORK, FIG as _FIG  # noqa: E402

OUT = _FIG
DROP = {'DINOv3 ViT-B ALL', 'DINOv3 ViT-B GFP'}
NEW = [R.Setting(f'subcell_finetuned_{ch}_vit_s42', 'EMBED', f'SC ft {n}ch/ViT', 'adapted',
                 hpa=WORK / f'runs/issue-33/scoring/allgenes-{ch}-attempt-001/scores/hpa/subcell_finetuned_{ch}_vit_s42')
       for ch, n in (('rbg', 3), ('bg', 2))]
for s_ in NEW:
    F.FAMILY.setdefault(s_.representation, ('SC ft', F._DEEP['subcell_finetuned_vit'], s_.name.split()[2]))


def build(settings, locs=None):
    display, query = {}, {}
    for s in settings:
        dc = pd.read_csv(s.hpa / 'display.csv')
        display[s.key] = dc[dc.channel == s.channel]
        query[s.key] = pd.read_parquet(s.hpa / f'{s.channel}-query-ap.parquet')
    ci = F.hpa_bootstrap(query, display)
    first = display[settings[0].key]
    val = lambda s, loc, col: float(display[s.key].set_index('hpa_location').loc[loc, col])  # noqa: E731
    if locs is None:   # column order of the 18-row list; fixed when rows are added
        locs = sorted(first.hpa_location, key=lambda loc: -sum(max(0, val(s, loc, 'mAP_hpa_norm')) for s in settings))
    values = np.array([[max(0, val(s, loc, 'mAP_hpa_norm')) for loc in locs] for s in settings])
    qv = np.array([[val(s, loc, 'corrected_p_value_hpa') for loc in locs] for s in settings])
    counts = {loc: int(first.set_index('hpa_location').loc[loc, 'measured_gene_count']) for loc in locs}
    build.qv, build.counts = qv, counts
    return F.hpa(values, settings, locs, qv, counts, ci), values, locs, ci


MAE = [R.Setting(f'subcell_finetuned_{ch}_mae_s42', 'EMBED', f'SC ft {n}ch/MAE', 'adapted',
                 hpa=WORK / f'runs/issue-33/scoring/allgenes-mae-{ch}-attempt-001/scores/hpa/subcell_finetuned_{ch}_mae_s42')
       for ch, n in (('rbg', 3), ('bg', 2))]   # issue #37 (scored under issue-33/scoring)
for s_ in MAE:
    F.FAMILY.setdefault(s_.representation, ('SC ft', F._DEEP['subcell_finetuned_vit'], s_.name.split()[2]))
# main Tables 1/2 rows with an HPA value, in the order of the appendix tables (Table 7); 13 rows before 2026-11-18
MAIN_ROWS = ['SC ft/ViT', 'SC ft/MAE', 'SC ft 3ch/ViT', 'SC ft 2ch/ViT', 'SC ft 3ch/MAE', 'SC ft 2ch/MAE', 'Cytoself',
             'SC frozen 4ch/ViT', 'SC frozen 4ch/MAE', 'SC frozen 3ch/MAE', 'SC frozen 3ch/ViT', 'SC frozen 2ch/ViT', 'SC frozen 2ch/MAE',
             'MorphEM ALL', 'MorphEM GFP', 'DINOv3 ViT-S ALL', 'DINOv3 ViT-S GFP', 'CellProfiler ALL', 'CellProfiler GFP',
             'Intensity ALL', 'Intensity context']


def plot(values, settings, locations, qvalues, counts, ci, vmax, side_xlim=None):
    """paper_figures.hpa with a fixed colour limit, so a row subset keeps the scale of the full figure. Height 1.2 + 0.3 per row."""
    n = len(settings)
    fig = F.plt.figure(figsize=(11, 1.2 + .3 * n))
    gs = fig.add_gridspec(1, 2, width_ratios=[len(locations), 4.2], wspace=.04)
    ax = fig.add_subplot(gs[0])
    annotation = np.array([[F.style.stars(qvalues[i, j]) + '\n' + f'{values[i, j]:.2f}' for j in range(len(locations))] for i in range(n)])
    xt = [loc.split('_')[0] + (' †' if loc.split('_')[0] in F.SPERM_TAIL else '') for loc in locations]
    F.sns.heatmap(values, annot=annotation, fmt='', cmap='Reds', vmin=0, vmax=vmax, linewidths=.4,
                  linecolor='white', xticklabels=xt, yticklabels=[F.row_label(s) for s in settings], annot_kws={'fontsize': 5},
                  cbar=False, ax=ax)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.tick_params(axis='y', rotation=0, labelsize=9)
    ax.tick_params(axis='x', rotation=45, labelsize=9)
    for label in ax.get_xticklabels():
        label.set_ha('right')
        if '†' in label.get_text():
            label.set_color('#7a1f1f')
    top = ax.secondary_xaxis('top')
    top.set_xticks(np.arange(len(locations)) + .5)
    top.set_xticklabels([f'n={counts[loc]}' for loc in locations], fontsize=5)
    top.tick_params(axis='x', length=0, pad=2)
    for i in range(1, n):
        if settings[i].group != settings[i - 1].group:
            ax.axhline(i, color='black', lw=.8)
    side = fig.add_subplot(gs[1], sharey=None)
    y = np.arange(n) + .5
    pts = np.array([ci[s.key][0] for s in settings])
    lo = np.array([ci[s.key][1] for s in settings])
    hi = np.array([ci[s.key][2] for s in settings])
    colors = [F.FAMILY[s.representation][1] for s in settings]
    side.hlines(y, lo, hi, color=colors, lw=1.6)
    side.scatter(pts, y, color=colors, s=14, zorder=3)
    side.set_ylim(n, 0)
    side.set_yticks([])
    side.set_xlabel('Mean norm mAP\n[gene-bootstrap 95% CI]', fontsize=8)
    side.tick_params(axis='x', labelsize=8)
    side.grid(axis='x', ls=':', lw=.5)
    if side_xlim is not None:
        side.set_xlim(side_xlim)
    for i in range(1, n):
        if settings[i].group != settings[i - 1].group:
            side.axhline(i, color='black', lw=.8)
    return fig


if __name__ == '__main__':
    base = R.hpa_settings()
    if '--check' in sys.argv:
        _, values, locs, _ = build(base)
        ref = pd.read_csv(OUT / 'hpa-data.csv')
        worst = 0.0
        for i, s in enumerate(base):
            r = ref[ref.setting == s.name].set_index('hpa_location')
            worst = max(worst, max(abs(values[i, j] - max(0, r.loc[loc, 'mAP_hpa_norm'])) for j, loc in enumerate(locs)))
        print('check: settings', len(base), 'max |diff| vs hpa-data.csv', worst)
    settings = []
    for s in base:
        if s.name in DROP:
            continue
        if s.name == 'Morphology-only':  # context-stain intensity baseline, renamed as in the main tables
            s = dataclasses.replace(s, name='Intensity context')
        settings.append(s)
        if s.name == 'SC ft/MAE':
            settings += NEW
    # The 18-row setting list of def47d9 (19 settings with HPA minus DINOv3 ViT-B) fixes the column order, the colour limit and
    # the bootstrap. The main-text figure shows the 13 rows of the 15-row main tables (2026-11-17). Stars: corrected_p_value_hpa of
    # each setting's display.csv, BH over the 21 locations within that setting, so they do not depend on which rows are shown.
    full, values, locs, ci = build(settings)
    side_xlim = full.axes[1].get_xlim()   # CI panel keeps the x range of the full figure
    print('full figure axes', len(full.axes), 'CI panel xlim', side_xlim)
    F.plt.close(full)
    qv, counts = build.qv, build.counts
    vmax = max(.05, float(values.max()))   # colour limit of the 18-row list
    # #37 MAE rows on the same columns; the bootstrap weights depend only on the seed and the (shared) gene list
    fig_m, vm, _locs_m, cim = build(MAE, locs)
    F.plt.close(fig_m)
    assert float(vm.max()) <= vmax, ('MAE row above the colour limit', float(vm.max()), vmax)
    settings, values, qv = settings + MAE, np.vstack([values, vm]), np.vstack([qv, build.qv])
    ci = {**ci, **cim}
    print('MAE rows: max cell', round(float(vm.max()), 4), '<= colour limit', round(vmax, 4), '| CI points',
          {s.name: round(cim[s.key][0], 3) for s in MAE}, 'within CI panel', side_xlim)
    name_idx = {s.name: i for i, s in enumerate(settings)}
    missing = [n for n in MAIN_ROWS if n not in name_idx]
    assert not missing, missing
    keep = [name_idx[n] for n in MAIN_ROWS]
    sub = [settings[i] for i in keep]
    fig = plot(values[keep], sub, locs, qv[keep], counts, ci, vmax, side_xlim)
    fig.savefig(OUT / 'hpa-main.pdf', bbox_inches='tight')
    if '--png' in sys.argv:   # preview for review (not a paper asset)
        fig.savefig(sys.argv[sys.argv.index('--png') + 1], dpi=150, bbox_inches='tight')
    with open(OUT / 'hpa-main-data.csv', 'w') as fh:   # data behind the PDF (data-hash check)
        fh.write('setting,hpa_location,mAP_hpa_norm_floored,corrected_p_value_hpa,mean,lo,hi,vmax\n')
        for i in keep:
            s = settings[i]
            for j, loc in enumerate(locs):
                fh.write(f'{s.name},{loc},{values[i, j]:.6f},{qv[i, j]:.6g},{ci[s.key][0]:.6f},{ci[s.key][1]:.6f},{ci[s.key][2]:.6f},{vmax:.6f}\n')
    print('figure height', 1.2 + .3 * len(settings), '->', 1.2 + .3 * len(sub), 'in (width 11 in)')
    for s in sub:
        print(f'{s.name:22s} {ci[s.key][0]:.3f}')
