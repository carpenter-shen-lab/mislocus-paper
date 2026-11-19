"""Bar panels shared by the pooled and gene-balanced result figures (scripts/28_plot_results.py)."""
from __future__ import annotations

import numpy as np

POOLED_MARKER = dict(marker='o', s=22, facecolors='none', edgecolors='black', linewidths=.9, zorder=3)
GENE_WEIGHTED_MARKER = dict(marker='D', s=14, color='#b5651d', zorder=4)


def significance_mark(q) -> str:
    """'*' for q < .05, '**' for q < .01, '' otherwise or when missing."""
    if q is None or not np.isfinite(q):
        return ''
    return '**' if q < .01 else '*' if q < .05 else ''


def bar_panel(ax, labels, values, *, color, ylabel, title=None, ylim=None, lo=None, hi=None, reference=None,
              reference_label='Pooled', bar_label='Gene-balanced', secondary=None, secondary_label='Gene-weighted', annotations=None,
              annotation_fontsize=8, tick_rotation=45, tick_fontsize=None, scale=1.0):
    """Bars of ``values`` with optional CI whiskers, hollow pooled markers and text annotations.

    With only ``values`` and ``annotations`` this draws exactly the original pooled bar style.
    Returns the x positions.
    """
    x = np.arange(len(labels))
    values = np.asarray(values, dtype=float) * scale
    ax.bar(x, values, color=color, label=None if reference is None else bar_label)
    if lo is not None and hi is not None:
        lo, hi = np.asarray(lo, dtype=float) * scale, np.asarray(hi, dtype=float) * scale
        ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(values)
        ax.errorbar(x[ok], values[ok], yerr=[values[ok] - lo[ok], hi[ok] - values[ok]], fmt='none', ecolor='#333333',
                    elinewidth=.8, capsize=2, zorder=2)
    if secondary is not None:
        ax.scatter(x, np.asarray(secondary, dtype=float) * scale, label=secondary_label, **GENE_WEIGHTED_MARKER)
    if reference is not None:
        ax.scatter(x, np.asarray(reference, dtype=float) * scale, label=reference_label, **POOLED_MARKER)
    kwargs = {} if tick_fontsize is None else {'fontsize': tick_fontsize}
    ax.set_xticks(x, labels, rotation=tick_rotation, ha='right' if tick_rotation not in (0, 90) else 'center', **kwargs)
    if annotations is not None:
        tops = values if lo is None or hi is None else np.fmax(values, hi)
        for i, text in enumerate(annotations):
            if text:
                ax.annotate(text, (i, tops[i] if np.isfinite(tops[i]) else 0), xytext=(0, 4),
                            textcoords='offset points', ha='center', fontsize=annotation_fontsize)
    ax.set(ylabel=ylabel)
    if title is not None:
        ax.set(title=title)
    if ylim is not None:
        ax.set(ylim=ylim)
    if reference is not None or secondary is not None:
        ax.legend(fontsize=7, frameon=False)
    return x
