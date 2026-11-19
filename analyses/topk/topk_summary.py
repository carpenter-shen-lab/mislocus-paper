"""Summarize nested top-K PA/HPA results against random-K and the full feature set.

Per (setting, K, selection), pooled over the six batches (T4 queries):
  mean_nmap      mean mAP_vs_ref_norm over allele x batch rows
  gene_macro     mean over genes of the per-gene mean (gene = allele prefix before '_')
  frac_q05       fraction of rows with BH q < 0.05
  row_hit        fraction of rows with reporting_hit (score > per-batch control p95 AND q < 0.05)
  sidak_hit      allele-level any-batch hit rate, Sidak rule of protocol v2: per batch threshold at the
                 linear quantile 0.95^(1/k) of that batch's LOO control scores (k = batches the allele is
                 scored in), plus the native BH gate; hit if any batch passes
Random-K: mean and 2.5/97.5 percentiles over the 20 draws; empirical one-sided p = (1 + #random >= top)/(1 + 20).
Full: run 002 PA outputs for the same setting (identical code path).
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host (paper/paths.py); set MISLOCUS_DATA and
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / 'paper'))  # MISLOCUS_WORK (outputs and unreleased inputs)
from paths import WORK, RUN002, WS  # noqa: E402,F401
import json, sys
from pathlib import Path
import numpy as np
import polars as pl

OUT = (WORK + 'runs/issue-7/topk/out')
R002 = (RUN002 + 'scores')
BATCHES = ['2024_01_23_Batch_7', '2024_02_06_Batch_8', '2025_01_27_Batch_13',
           '2025_01_28_Batch_14', '2025_03_17_Batch_15', '2025_03_17_Batch_16']
SETTINGS = {'cellprofiler-ALL': ('cellprofiler', 'ALL'), 'cellprofiler-GFP': ('cellprofiler', 'GFP'),
            'subcell_finetuned_vit-EMBED': ('subcell_finetuned_vit', 'EMBED')}


def metrics(dirs):
    scores, thr_rows = [], []
    for b, d in dirs.items():
        s = pl.read_parquet(d / 'scores.parquet').select('Metadata_gene_allele', 'mAP_vs_ref_norm', 'below_corrected_p_vs_ref', 'reporting_hit')
        c = pl.read_parquet(d / 'controls.parquet')['mAP_vs_ref_norm'].to_numpy()
        scores.append(s.with_columns(batch=pl.lit(b)))
        thr_rows.append((b, c))
    s = pl.concat(scores)
    ctrl = dict(thr_rows)
    k = s.group_by('Metadata_gene_allele').agg(pl.len().alias('k'))
    s = s.join(k, on='Metadata_gene_allele')
    thr = [float(np.quantile(ctrl[b], 0.95 ** (1 / kk), method='linear')) for b, kk in zip(s['batch'], s['k'])]
    s = s.with_columns(sidak=(pl.col('mAP_vs_ref_norm') > pl.Series(thr)) & pl.col('below_corrected_p_vs_ref'),
                       gene=pl.col('Metadata_gene_allele').str.split('_').list.first())
    allele = s.group_by('Metadata_gene_allele').agg(pl.col('sidak').any())
    gm = s.group_by('gene').agg(pl.col('mAP_vs_ref_norm').mean())
    return dict(rows=s.height, alleles=allele.height, mean_nmap=s['mAP_vs_ref_norm'].mean(),
                median_nmap=s['mAP_vs_ref_norm'].median(), gene_macro=gm['mAP_vs_ref_norm'].mean(),
                frac_q05=s['below_corrected_p_vs_ref'].mean(), row_hit=s['reporting_hit'].mean(),
                sidak_hit=allele['sidak'].mean())


def hpa_metrics(d):
    dc = pl.read_csv(d / 'display.csv')
    return dict(hpa_mean=dc['display_mAP_hpa_norm'].mean(), hpa_sig=int(dc['below_corrected_p_hpa'].sum()))


def main():
    rows = []
    for s, (model, ch) in SETTINGS.items():
        full = metrics({b: R002 / 'pa' / model / ch / b for b in BATCHES})
        hd = R002 / 'hpa' / model
        dc = pl.read_csv(hd / 'display.csv').filter(pl.col('channel') == ch)
        rows.append(dict(setting=s, K='full', selection='full', **full,
                         hpa_mean=dc['display_mAP_hpa_norm'].mean(), hpa_sig=int(dc['below_corrected_p_hpa'].sum())))
        base = OUT / 'pa' / s
        if not base.exists():
            continue
        for kd in sorted(base.iterdir()):
            K = int(kd.name[1:])
            for sd in sorted(kd.iterdir()):
                dirs = {b: sd / b for b in BATCHES}
                if not all((d / 'scores.parquet').exists() for d in dirs.values()):
                    continue
                r = dict(setting=s, K=str(K), selection=sd.name, **metrics(dirs))
                hp = OUT / 'hpa' / s / f'K{K:03d}-{sd.name}'
                if (hp / 'display.csv').exists():
                    r.update(hpa_metrics(hp))
                rows.append(r)
    t = pl.DataFrame(rows, infer_schema_length=None)
    t.write_csv(OUT / 'topk-subsets.csv')
    summ = []
    cols = ['mean_nmap', 'gene_macro', 'frac_q05', 'row_hit', 'sidak_hit', 'hpa_mean', 'hpa_sig']
    for (s, K), g in t.filter(pl.col('K') != 'full').group_by(['setting', 'K']):
        top = g.filter(pl.col('selection') == 'top')
        rnd = g.filter(pl.col('selection').str.starts_with('rand'))
        if top.is_empty():
            continue
        r = dict(setting=s, K=int(K), n_random=rnd.height)
        for c in cols:
            if c not in g.columns or top[c].null_count():
                continue
            tv = float(top[c][0]); rv = rnd[c].drop_nulls().to_numpy()
            r[f'{c}_top'] = tv
            if len(rv):
                r[f'{c}_rand_mean'] = float(rv.mean()); r[f'{c}_rand_lo'] = float(np.quantile(rv, .025)); r[f'{c}_rand_hi'] = float(np.quantile(rv, .975))
                r[f'{c}_p_top_gt_rand'] = float((1 + (rv >= tv).sum()) / (1 + len(rv)))
        fr = t.filter((pl.col('setting') == s) & (pl.col('K') == 'full'))
        for c in cols:
            r[f'{c}_full'] = float(fr[c][0])
        summ.append(r)
    sm = pl.DataFrame(summ, infer_schema_length=None).sort('setting', 'K')
    sm.write_csv(OUT / 'topk-summary.csv')
    with pl.Config(tbl_rows=100, tbl_cols=40, tbl_width_chars=300, float_precision=3):
        for c in ['mean_nmap', 'gene_macro', 'sidak_hit', 'row_hit', 'hpa_mean']:
            sel = [x for x in ['setting', 'K', f'{c}_top', f'{c}_rand_mean', f'{c}_rand_lo', f'{c}_rand_hi', f'{c}_p_top_gt_rand', f'{c}_full'] if x in sm.columns]
            print(c); print(sm.select(sel))
    plot(sm)


def plot(sm):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics_ = [('mean_nmap', 'PA mean normalized mAP (T4)'), ('sidak_hit', 'PA allele hit rate (Sidak any-batch)'), ('hpa_mean', 'HPA mean display score')]
    settings = sorted(sm['setting'].unique())
    fig, axes = plt.subplots(len(metrics_), len(settings), figsize=(4.2 * len(settings), 3.2 * len(metrics_)), squeeze=False)
    for j, s in enumerate(settings):
        g = sm.filter(pl.col('setting') == s).sort('K')
        for i, (c, lab) in enumerate(metrics_):
            ax = axes[i][j]
            if f'{c}_top' not in g.columns:
                continue
            K = g['K'].to_numpy()
            ax.fill_between(K, g[f'{c}_rand_lo'].to_numpy(), g[f'{c}_rand_hi'].to_numpy(), color='0.8', label='random-K 95% range')
            ax.plot(K, g[f'{c}_rand_mean'].to_numpy(), color='0.4', ls='--', label='random-K mean')
            ax.plot(K, g[f'{c}_top'].to_numpy(), 'o-', color='C0', label='nested top-K (T1-T3 ranking)')
            ax.axhline(g[f'{c}_full'][0], color='C3', ls=':', label='full feature set')
            ax.set_xscale('log'); ax.set_xticks(K); ax.set_xticklabels(K)
            ax.set_title(f'{s}', fontsize=9); ax.set_ylabel(lab, fontsize=8); ax.set_xlabel('K')
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / 'topk-curves.png', dpi=130)


if __name__ == '__main__':
    main()
