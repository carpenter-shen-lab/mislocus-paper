#!/usr/bin/env python3
"""Issue #3: HPA localization retrieval on held-out vs seen genes (descriptive).

Reads each setting's completed HPA evaluation (<root>/<rep>/EMBED-query-ap.parquet: one row per
gene x HPA location query, T4 disease_wt reference medians) and reports the mean normalized AP
over queries of held-out genes and of seen genes, on the queries shared by all settings, with a
gene bootstrap 95% CI, plus paired gene-mean deltas (Wilcoxon) for the given comparisons.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--setting', nargs=3, action='append', required=True, metavar=('LABEL', 'HPA_ROOT', 'REP'))
    ap.add_argument('--split', type=Path, required=True)
    ap.add_argument('--comparisons', nargs='+', default=['holdout:s42', 'holdout:frozen4ch', 's42:frozen4ch'])
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    held = set(json.loads(a.split.read_text())['split']['held_out_genes'])
    frames = []
    for label, root, rep in a.setting:
        rep, _, channel = rep.partition(':')  # 'name' (EMBED) or 'name:channel', e.g. cytoself:combined
        q = pd.read_parquet(Path(root) / rep / f"{channel or 'EMBED'}-query-ap.parquet")
        frames.append(q.set_index(['Metadata_symbol', 'Metadata_hpa_locations'])['normalized_average_precision'].rename(label))
    wide = pd.concat(frames, axis=1, join='inner').reset_index()
    wide['held_out'] = wide.Metadata_symbol.isin(held)
    labels = [s[0] for s in a.setting]
    rng = np.random.default_rng(0)
    report = {}
    for subset, part in (('held_out', wide[wide.held_out]), ('seen', wide[~wide.held_out])):
        gene_means = part.groupby('Metadata_symbol')[labels].mean()
        genes = gene_means.index.to_numpy()
        boot = rng.integers(0, len(genes), (2000, len(genes)))
        row = {'n_queries': len(part), 'n_genes': len(genes), 'per_setting': {}, 'comparisons': {}}
        for lab in labels:
            vals = part.groupby('Metadata_symbol')[lab].apply(np.asarray)
            draws = [np.concatenate(vals.iloc[b].to_numpy()).mean() for b in boot]
            row['per_setting'][lab] = {'mean_norm_ap': float(part[lab].mean()), 'ci': [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]}
        for comp in a.comparisons:
            x, y = comp.split(':')
            if x in labels and y in labels:
                d = (gene_means[x] - gene_means[y]).to_numpy()
                bd = [d[b].mean() for b in boot]
                row['comparisons'][comp] = {'mean_gene_delta': float(d.mean()), 'ci': [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))],
                                            'wilcoxon_p': float(stats.wilcoxon(d).pvalue) if np.any(d) else float('nan')}
        report[subset] = row
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
