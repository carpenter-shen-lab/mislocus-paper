"""Non-circular top-K figure with PA mAP_norm floored at 0 per variant (as in Table 1).
Rows: PA gene-balanced mAP_norm (floored), Sidak hit rate. Columns: CellProfiler GFP, CellProfiler ALL, SC ft/ViT (fine-tuned SubCell ViT).
One legend for the figure, below the panels (2026-11-18; it covered the CellProfiler GFP curves at K = 50-100 before).
Red line: top-K; grey band: random-K 2.5-97.5% (20 draws), dashed grey: random mean; dashed black: full feature set.
Usage: python plot_topk_floored.py <summary.csv> <out_prefix>"""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import polars as pl
sm = pl.read_csv(sys.argv[1]).sort('setting', 'K')
out = sys.argv[2]
cols = [('cellprofiler-GFP', 'CellProfiler GFP'), ('cellprofiler-ALL', 'CellProfiler ALL'), ('subcell_finetuned_vit-EMBED', 'SC ft/ViT')]
rows = [('gene_macro_floor', 'PA gene-balanced mAP$_{norm}$\n(floored at 0)'), ('sidak_hit', 'PA Šidák hit rate')]
fig, axes = plt.subplots(len(rows), len(cols), figsize=(10, 5.6), sharex=True)
for j, (s, title) in enumerate(cols):
    g = sm.filter(pl.col('setting') == s)
    K = g['K'].to_numpy()
    for i, (c, lab) in enumerate(rows):
        ax = axes[i, j]
        ax.fill_between(K, g[f'{c}_rand_lo'].to_numpy(), g[f'{c}_rand_hi'].to_numpy(), color='0.85', label='random-K 95% range')
        ax.plot(K, g[f'{c}_rand_mean'].to_numpy(), color='0.45', ls='--', lw=1, label='random-K mean')
        ax.plot(K, g[f'{c}_top'].to_numpy(), color='#c0392b', marker='o', ms=3, lw=1.5, label='top-K (ranked on T1-T3)')
        ax.axhline(float(g[f'{c}_full'][0]), color='k', ls=':', lw=1, label='full feature set')
        ax.set_xscale('log'); ax.set_xticks([10, 25, 50, 100, 200]); ax.set_xticklabels(['10', '25', '50', '100', '200'])
        if i == 0:
            ax.set_title(title, fontsize=10)
        if j == 0:
            ax.set_ylabel(lab, fontsize=9)
        if i == len(rows) - 1:
            ax.set_xlabel('K (features)', fontsize=9)
        ax.tick_params(labelsize=8)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.tight_layout(rect=(0, 0.07, 1, 1))   # leave a strip below the panels for the shared legend; the panels keep their layout
fig.legend(handles, labels, loc='lower center', ncol=len(labels), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.005))
for ext in ('pdf', 'png'):
    fig.savefig(f'{out}.{ext}', dpi=200)
print('saved', out)
