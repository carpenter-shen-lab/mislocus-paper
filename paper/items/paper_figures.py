"""Issue #28: protocol-v2 paper figures in the original paper style (``paper_style.py``, copied verbatim
from the release candidate). Functions take plotted data (also written to the ``-data.csv``) and
return a matplotlib figure; nothing here computes a reported statistic except the HPA gene
bootstrap, which follows #7 (``runs/issue-7/hpa/hpa_table.py``) exactly.
"""
from __future__ import annotations

import math

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import paper_style as style
import registry as R

# Bracket families: (family label, colour key) and the tick label of each setting.
_DEEP = dict(zip(style.REP_ORDER, sns.color_palette('deep', 9)))
_EXTRA = sns.color_palette('dark', 10)
FAMILY = {
    'subcell_finetuned_vit': ('SC ft', _DEEP['subcell_finetuned_vit'], 'ViT'),
    'subcell_finetuned_mae': ('SC ft', _DEEP['subcell_finetuned_vit'], 'MAE'),
    'cytoself': ('Cytoself', _DEEP['cytoself'], None),
    'subcell_frozen_rybg_vit': ('SC 4ch', _DEEP['subcell_portable_rybg_mae'], 'ViT'),
    'subcell_frozen_rybg_mae': ('SC 4ch', _DEEP['subcell_portable_rybg_mae'], 'MAE'),
    'subcell_portable_rbg_mae': ('SC 3ch', _DEEP['subcell_portable_rbg_mae'], 'MAE'),
    'subcell_portable_rbg_vit': ('SC 3ch', _DEEP['subcell_portable_rbg_mae'], 'ViT'),
    'subcell_frozen_bg_vit': ('SC 2ch', _DEEP['subcell_portable_bg_vit'], 'ViT'),
    'subcell_frozen_bg_mae': ('SC 2ch', _DEEP['subcell_portable_bg_vit'], 'MAE'),
    'vit': ('MorphEM', _DEEP['vit'], None),
    'dino_vits16': ('DINOv3-S', _EXTRA[4], None),
    'dino_vitb16': ('DINOv3-B', _EXTRA[0], None),
    'cellprofiler': ('CellProfiler', _DEEP['cellprofiler'], None),
    'intensity_only': ('Intensity', (0.35, 0.35, 0.35), None),
    'cell_count': ('Cell count', (0.55, 0.55, 0.55), 'site'),
    'cell_count_abundance': ('Cell count', (0.55, 0.55, 0.55), 'well'),
}
SPERM_TAIL = ('End-piece', 'Mid-piece', 'Principal-piece')


def tick_label(s) -> str:
    family, _, tick = FAMILY[s.representation]
    return tick or s.channel


def row_label(s) -> str:
    return s.name


def family_brackets(ax, settings, heatmap=False, rotation=50, fontsize=12, pad=0.0):
    """Original-style coloured brackets, one per consecutive family (as ``paper_style.brackets``)."""
    groups = []
    for i, s in enumerate(settings):
        label, color, _ = FAMILY[s.representation]
        if groups and groups[-1][0] == label:
            groups[-1][2].append(i)
        else:
            groups.append((label, color, [i]))
    if heatmap:
        bracket_y, text_y = -.6, -1.1
    else:
        low, high = ax.get_ylim()
        bracket_y, text_y = high + (.015 + pad) * (high - low), high + (.03 + pad) * (high - low)
    for label, color, idx in groups:
        start, end = (idx[0] + .05, idx[-1] + .95) if heatmap else (idx[0] - .4, idx[-1] + .4)
        ax.plot([start, end], [bracket_y, bracket_y], color=color, lw=2, clip_on=False)
        ax.text((start + end) / 2, text_y, label, ha='left', va='bottom', rotation=rotation, fontsize=fontsize,
                color=color, fontweight='bold', clip_on=False)


def group_separators(ax, settings, vertical=True):
    for i in range(1, len(settings)):
        if settings[i].group != settings[i - 1].group:
            (ax.axvline if vertical else ax.axhline)(i - .5, color='#888888', lw=.8, ls='--', zorder=0)


# ----------------------------------------------------------------------------- Fig. 3 (ClinVar violins)
def clinical(rows: pd.DataFrame, settings, stats: pd.DataFrame, task: str):
    """Violins of v2 scores by ClinVar P/LP vs B/LB; stars: BH MWU (top) and within-gene BH (second row)."""
    frame = rows.copy()
    frame['setup'] = frame['representation'] + ' / ' + frame['channel']
    order = [s.representation + ' / ' + s.channel for s in settings]
    width = max(9, .45 * len(settings) + 2.5)
    fig, ax = plt.subplots(figsize=(width, 5.5))
    fig.subplots_adjust(left=.09, right=.98, top=.78, bottom=.25)
    sns.violinplot(data=frame, x='setup', y='score', order=order, hue='label', hue_order=['Pathogenic', 'Benign'], split=False,
                   dodge=True, width=.75, palette=style.PB, cut=0, inner='box', density_norm='width', linewidth=.6,
                   inner_kws={'box_width': 3.5, 'whis_width': .9, 'color': 'white'}, ax=ax)
    for i, s in enumerate(settings):
        st = stats[(stats.representation == s.representation) & (stats.channel == s.channel)].iloc[0]
        for label, offset, nkey in [('Pathogenic', -.2, 'n_pathogenic'), ('Benign', .2, 'n_benign')]:
            values = frame[(frame.representation == s.representation) & (frame.channel == s.channel) & (frame.label == label)].score
            assert len(values) == int(st[nkey]), (s.key, label, len(values), st[nkey])
            ax.scatter([i + offset], [np.median(values)], marker='_', s=90, linewidths=1.8, color='black', zorder=10)
    np.random.seed(42)  # presentation-only jitter, never used for scores or tests
    sns.stripplot(data=frame, x='setup', y='score', order=order, hue='label', hue_order=['Pathogenic', 'Benign'], dodge=True,
                  size=1, alpha=.4, palette='dark:black', jitter=.10, ax=ax, legend=False)
    floor = .4 if task == 'xgb' else -.5
    low = min(floor, math.floor(float(frame['score'].min()) * 10) / 10)
    ax.set_ylim(low, 1)
    ax.axhline(.5 if task == 'xgb' else 0, ls=':', c='black', lw=.7, alpha=.5)
    ax.set_xticks(range(len(settings)), [tick_label(s) for s in settings], rotation=45, ha='right', fontsize=11)
    ax.set_xlabel('')
    ax.set_ylabel('AUROC (T4, v2)' if task == 'xgb' else 'mAP norm (T4)')
    ax.legend(title='ClinVar', loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2, frameon=False, fontsize=12, title_fontsize=12)
    group_separators(ax, settings)
    family_brackets(ax, settings, fontsize=11, pad=.09)
    for i, s in enumerate(settings):
        st = stats[(stats.representation == s.representation) & (stats.channel == s.channel)].iloc[0]
        ax.text(i, 1 + .045 * (1 - low), style.stars(float(st['MWU_q'])), ha='center', va='bottom', fontsize=10, fontweight='bold', clip_on=False)
        ax.text(i, 1 + .005 * (1 - low), style.stars(float(st['within_q'])).replace('*', '†'), ha='center', va='bottom',
                fontsize=8, color='#444444', clip_on=False)
    return fig


# ----------------------------------------------------------------------------- Lacoste label violins (paper Fig. 8)
LACOSTE = {'Mislocalized': '#be7520', 'Not mislocalized': '#1c6963'}  # sampled from the original paper figure


def lacoste(rows: pd.DataFrame, settings, stats: pd.DataFrame, task: str):
    """Paper Fig. 8 style: score violins split by the authors' L0 label; star = BH Mann-Whitney q<0.05 (label-metrics)."""
    frame = rows.copy()
    frame['setup'] = frame['representation'] + ' / ' + frame['channel']
    order = [s.representation + ' / ' + s.channel for s in settings]
    width = max(9, .45 * len(settings) + 2.5)
    fig, ax = plt.subplots(figsize=(width, 5.5))
    fig.subplots_adjust(left=.09, right=.98, top=.78, bottom=.25)
    hue = ['Mislocalized', 'Not mislocalized']
    sns.violinplot(data=frame, x='setup', y='score', order=order, hue='label', hue_order=hue, dodge=True, width=.75,
                   palette=LACOSTE, cut=0, inner='box', density_norm='width', linewidth=.6,
                   inner_kws={'box_width': 3.5, 'whis_width': .9, 'color': 'white'}, ax=ax)
    for i, s in enumerate(settings):
        st = stats[(stats.representation == s.representation) & (stats.channel == s.channel)].iloc[0]
        for label, offset, nkey in [('Mislocalized', -.2, 'n_pos'), ('Not mislocalized', .2, 'n_neg')]:
            values = frame[(frame.representation == s.representation) & (frame.channel == s.channel) & (frame.label == label)].score
            assert len(values) == int(st[nkey]), (s.key, label, len(values), st[nkey])
            ax.scatter([i + offset], [np.median(values)], marker='_', s=90, linewidths=1.8, color='black', zorder=10)
    np.random.seed(42)  # presentation-only jitter
    sns.stripplot(data=frame, x='setup', y='score', order=order, hue='label', hue_order=hue, dodge=True, size=2, alpha=.6,
                  palette='dark:black', jitter=.10, ax=ax, legend=False)
    floor = .4 if task == 'xgb' else -.5
    low = min(floor, math.floor(float(frame['score'].min()) * 10) / 10)
    ax.set_ylim(low, 1)
    ax.axhline(.5 if task == 'xgb' else 0, ls=':', c='black', lw=.7, alpha=.5)
    ax.set_xticks(range(len(settings)), [tick_label(s) for s in settings], rotation=45, ha='right', fontsize=11)
    ax.set_xlabel('')
    ax.set_ylabel('AUROC (T4, v2)' if task == 'xgb' else 'mAP norm (T4)')
    ax.legend(title='Lacoste (authors\' L0 labels)', loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2, frameon=False,
              fontsize=12, title_fontsize=12)
    group_separators(ax, settings)
    family_brackets(ax, settings, fontsize=11, pad=.06)
    for i, s in enumerate(settings):
        st = stats[(stats.representation == s.representation) & (stats.channel == s.channel)].iloc[0]
        ax.text(i, 1 + .01 * (1 - low), '*' if float(st['MWU_q']) < .05 else '', ha='center', va='bottom', fontsize=12,
                fontweight='bold', clip_on=False)
        ax.text(i, low + .01 * (1 - low), f"{st['AUROC']:.2f}", ha='center', va='bottom', fontsize=7, color='#333333')
    return fig


# ----------------------------------------------------------------------------- correlation heatmaps
def correlation(matrix, settings):
    n = len(settings)
    size = max(7.45, .38 * n + 2)
    fig, ax = plt.subplots(figsize=(size, size))
    annotation = np.array([[f'{x:+.2f}' for x in row] for row in matrix])
    sns.heatmap(matrix, annot=annotation, fmt='', cmap='RdBu_r', vmin=-1, vmax=1, center=0, xticklabels=[tick_label(s) for s in settings],
                yticklabels=[row_label(s) for s in settings], linewidths=.4, linecolor='white', square=True,
                cbar_kws={'label': 'Pearson r', 'shrink': .6}, annot_kws={'fontsize': 5.5 if n > 12 else 7}, ax=ax)
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.tick_params(axis='y', rotation=0, labelsize=10)
    ax.tick_params(axis='x', labelsize=10)
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha('right')
        label.set_rotation_mode('anchor')
    family_brackets(ax, settings, heatmap=True, fontsize=10)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------- HPA
def hpa_bootstrap(query_ap: dict, display: dict, n_boot=2000, seed=0):
    """Gene-bootstrap of the mean display normalized mAP, exactly as #7 (hpa_table.py).

    query_ap[key]: frame with Metadata_symbol, Metadata_hpa_locations, normalized_average_precision.
    display[key]: display.csv rows of that channel (hpa_location, display_mAP_hpa_norm).
    Returns {key: (point, lo, hi)}; asserts the point estimate reproduces display.csv.
    """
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


def hpa(values, settings, locations, qvalues, counts, ci):
    """Original HPA heatmap plus a right panel with the gene-bootstrap mean [95% CI]; sperm-tail columns flagged."""
    n = len(settings)
    fig = plt.figure(figsize=(11, 1.2 + .3 * n))
    gs = fig.add_gridspec(1, 2, width_ratios=[len(locations), 4.2], wspace=.04)
    ax = fig.add_subplot(gs[0])
    annotation = np.array([[style.stars(qvalues[i, j]) + '\n' + f'{values[i, j]:.2f}' for j in range(len(locations))] for i in range(n)])
    xt = [loc.split('_')[0] + (' †' if loc.split('_')[0] in SPERM_TAIL else '') for loc in locations]
    sns.heatmap(values, annot=annotation, fmt='', cmap='Reds', vmin=0, vmax=max(.05, float(values.max())), linewidths=.4,
                linecolor='white', xticklabels=xt, yticklabels=[row_label(s) for s in settings], annot_kws={'fontsize': 5},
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
    colors = [FAMILY[s.representation][1] for s in settings]
    side.hlines(y, lo, hi, color=colors, lw=1.6)
    side.scatter(pts, y, color=colors, s=14, zorder=3)
    side.set_ylim(n, 0)
    side.set_yticks([])
    side.set_xlabel('Mean norm mAP\n[gene-bootstrap 95% CI]', fontsize=8)
    side.tick_params(axis='x', labelsize=8)
    side.grid(axis='x', ls=':', lw=.5)
    for i in range(1, n):
        if settings[i].group != settings[i - 1].group:
            side.axhline(i, color='black', lw=.8)
    return fig


# ----------------------------------------------------------------------------- control distributions
CONTROL_LABEL = {   # visible legend text (2026-11-18: no protocol names): which control null each task calibrates on
    'xgb': 'Control (filtered like variants)',   # same-allele different-well NC/PC pairs that pass the variant filter
    'pa': 'Control (leave-one-well-out)',         # each NC/PC well vs the other wells of the same allele and platemap
}


def control_panel(ax, variants, controls, thresholds, task, channel, title=None):
    """``paper_style.control_panel`` with both thresholds: p95 (k=1) and Šidák k=2. ``title`` defaults to the channel."""
    values = list(variants) + list(controls)
    low = math.floor(min(values) * 10) / 10
    low = min(.3, low) if task == 'xgb' else min(-.25, low)
    bins = np.linspace(low, 1, 31)
    for group, color, label in [(controls, '#1f77b4', CONTROL_LABEL[task]),
                                (variants, '#ff7f50', 'Experimental')]:
        ax.hist(group, bins=bins, density=True, alpha=.5, color=color, label=f'{label} (n={len(group)})')
    ax.axvline(thresholds[0], color='#2925a9', ls='--', lw=1.5, label=f'p95={thresholds[0]:.3f}')
    ax.axvline(thresholds[1], color='#2925a9', ls=':', lw=1.5, label=f'Šidák k=2: {thresholds[1]:.3f}')
    ax.set(xlabel='AUROC' if task == 'xgb' else 'mAP_vs_ref_norm', ylabel='Density', title=title or channel, xlim=(low, 1))
    ax.legend(loc='upper left', fontsize=7)
    ax.spines['top'].set_visible(True)
    ax.spines['right'].set_visible(True)
    ax.tick_params(labelsize=10)


# ----------------------------------------------------------------------------- #21 channel attribution
def channel_attribution(overlap: pd.DataFrame, enrichment: pd.DataFrame, shares: pd.DataFrame | None = None):
    """Hit overlap of GFP-only vs all-channel settings (v2, Šidák, any-available) and P/LP share per group."""
    pairs = [('xgb', 'cellprofiler'), ('xgb', 'vit'), ('pa', 'cellprofiler'), ('pa', 'vit')]
    names = {'cellprofiler': 'CellProfiler', 'vit': 'MorphEM'}
    ncols = 2 if shares is None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(5.5 * ncols, 3.8), layout='constrained')
    ax = axes[0]
    parts = [('n_both', 'both', '#4c72b0'), ('n_gfp_only', 'GFP only', '#55a868'), ('n_all_only', 'ALL only', '#c44e52')]
    labels = []
    for i, (task, pair) in enumerate(pairs):
        r = overlap[(overlap.task == task) & (overlap.pair == pair)].iloc[0]
        left = 0
        for col, lab, color in parts:
            share = r[col] / r['n']
            ax.barh(i, share, left=left, color=color, label=lab if i == 0 else None)
            if r[col]:
                ax.text(left + share / 2, i, str(int(r[col])), ha='center', va='center', fontsize=8, color='white')
            left += share
        labels.append(f'{task.upper()} {names[pair]}')
    ax.set_yticks(range(len(pairs)), labels)
    ax.invert_yaxis()
    ax.set_xlabel('Fraction of alleles that are hits')
    ax.legend(fontsize=8, loc='lower right')
    ax.set_title('Hit overlap, protein channel vs all channels', fontsize=10)
    ax = axes[1]
    groups = [('both', 'both'), ('gfp_only', 'GFP only'), ('all_only', 'ALL only'), ('neither', 'neither')]
    group_colors = {'both': '#4c72b0', 'gfp_only': '#55a868', 'all_only': '#c44e52', 'neither': '#8c8c8c'}
    width = .2
    for j, (g, lab) in enumerate(groups):
        xs, ys, los, his = [], [], [], []
        for i, (task, pair) in enumerate(pairs):
            r = enrichment[(enrichment.task == task) & (enrichment.pair == pair) & (enrichment.group == g)]
            if r.empty or not r.iloc[0]['clinvar_labelled']:
                continue
            r = r.iloc[0]
            xs.append(i + (j - 1.5) * width)
            ys.append(r.plp_share)
            los.append(r.plp_share - r.plp_share_lo)
            his.append(r.plp_share_hi - r.plp_share)
        ax.errorbar(xs, ys, yerr=[los, his], fmt='o', ms=4, capsize=2, label=lab, color=group_colors[g])
    ax.set_xticks(range(len(pairs)), labels, rotation=20, ha='right')
    ax.set_ylabel('ClinVar P/LP share [gene-bootstrap 95% CI]')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=2, loc='lower left')
    ax.set_title('ClinVar P/LP share by hit group', fontsize=10)
    if shares is not None:
        ax = axes[2]
        families = [('GFP', '#55a868'), ('DNA', '#4c72b0'), ('AGP', '#dd8452'), ('Mito', '#8172b3')]
        for i, (g, lab) in enumerate(groups):
            bottom = 0
            for fam, color in families:
                r = shares[(shares.group == g) & (shares.family == fam)].iloc[0]
                ax.bar(i, r.mean_share, bottom=bottom, color=color, label=fam if i == 0 else None, width=.6)
                bottom += r.mean_share
            n = int(shares[(shares.group == g) & (shares.family == 'GFP')].iloc[0].n)
            ax.text(i, 1.01, f'n={n}', ha='center', va='bottom', fontsize=8)
        ax.set_xticks(range(len(groups)), [lab for _, lab in groups])
        ax.set_ylim(0, 1.08)
        ax.set_ylabel('Mean XGB gain share (CellProfiler ALL)')
        ax.legend(fontsize=8, ncol=4, loc='upper center', bbox_to_anchor=(.5, -.12), frameon=False)
        ax.set_title('Feature-family gain share by hit group', fontsize=10)
    return fig


# ----------------------------------------------------------------------------- #7 nested top-K
def topk_nested(summary: pd.DataFrame):
    """Nested (non-circular) top-K vs random-K feature subsets: PA gene-macro mAP and Šidák hit rate."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    colors = {'cellprofiler-ALL': _DEEP['cellprofiler'], 'cellprofiler-GFP': tuple(.6 * c for c in mcolors.to_rgb(_DEEP['cellprofiler'])),
              'subcell_finetuned_vit-EMBED': _DEEP['subcell_finetuned_vit']}
    names = {'cellprofiler-ALL': 'CellProfiler / ALL', 'cellprofiler-GFP': 'CellProfiler / GFP', 'subcell_finetuned_vit-EMBED': 'SC ft/ViT'}
    for ax, metric, ylabel in [(axes[0], 'gene_macro', 'PA gene-macro mAP$_\\mathrm{norm}$'), (axes[1], 'sidak_hit', 'PA Šidák hit rate')]:
        for setting, sub in summary.groupby('setting', sort=False):
            sub = sub.sort_values('K')
            c = colors[setting]
            ax.plot(sub.K, sub[f'{metric}_top'], marker='o', ms=4, color=c, label=f'{names[setting]} top-K')
            ax.fill_between(sub.K, sub[f'{metric}_rand_lo'], sub[f'{metric}_rand_hi'], color=c, alpha=.15, lw=0)
            ax.axhline(sub[f'{metric}_full'].iloc[0], color=c, ls='--', lw=.8, alpha=.7)
        ax.set_xscale('log')
        ax.set_xticks([10, 25, 50, 100, 200], ['10', '25', '50', '100', '200'])
        ax.minorticks_off()
        ax.set_xlabel('K (features; nested importance ranking, log scale)')
        ax.set_ylabel(ylabel)
        ax.grid(True, ls=':', lw=.4, alpha=.5)
    axes[0].legend(fontsize=7)
    return fig


def save(fig, out_dir, name, tight=True):
    paths = []
    for suffix in ['pdf', 'png', 'svg']:
        path = out_dir / f'{name}.{suffix}'
        fig.savefig(path, dpi=200, bbox_inches='tight' if tight else None, metadata={'Date': None} if suffix == 'svg' else None)
        paths.append(path)
    plt.close(fig)
    return paths
