#!/usr/bin/env python3
"""Pre-declare the held-out-gene split for issue #3 (Rebuttal A).

Pool: genes with >=1 variant in the run 002 XGB T4 `any_available` cohort (the
cohort is shared across the 9 settings; read from subcell_finetuned_vit rows).
Strata: scored-variant bin (1 / 2-4 / 5-14 / 15+) x any ClinVar B/LB allele.
Per stratum, quota k = floor(0.2 * n + 0.5) (at least the number of forced
held-out genes in it). Forced held-out genes fill the quota first; the remaining
slots are drawn without replacement from the stratum's other genes (forced-train
genes excluded), with one numpy Generator seeded 2026, strata in sorted order and
candidates sorted by name. HPA compartment balance is reported, not stratified.

The output JSON carries `split_sha256`: sha256 of the canonical JSON (sorted keys,
no whitespace) of the `split` block. Commit it before any held-out training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

BINS = [(1, 1, '1'), (2, 4, '2-4'), (5, 14, '5-14'), (15, 10 ** 9, '15+')]
SEED = 2026
FRACTION = 0.2
FORCED_HELD_OUT = ['NR0B1', 'PMP22', 'RP2', 'RPS19']  # genes of the 9 L0_author (Lacoste) positives
FORCED_TRAIN = ['CCM2']
CONTROL_GENES = ['ALK', 'EGFP', 'MAPK9', 'PRKACB', 'PTK2B', 'RHEB', 'SLIRP']  # never in the pool; stay in training


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha256(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def variant_bin(n):
    return next(label for lo, hi, label in BINS if lo <= n <= hi)


def gene_table(allele_summary, clinical, representation='subcell_finetuned_vit'):
    summary = allele_summary[(allele_summary.representation == representation)]
    cohort = summary.loc[summary.cohort == 'any_available', 'allele'].drop_duplicates()
    pairs = set(summary.loc[summary.cohort == 'complete_pair_any', 'allele'])
    clin = clinical[(clinical.predictor == 'clinvar') & (clinical.cohort == 'any_available')
                    & (clinical.representation == representation)].drop_duplicates('allele')
    clin = clin.set_index('allele')
    alleles = pd.DataFrame({'allele': cohort.to_numpy()})
    alleles['gene'] = alleles.allele.str.split('_').str[0]
    alleles['coarse'] = alleles.allele.map(clin.coarse_label)
    alleles['strict'] = alleles.allele.map(clin.strict_label)
    alleles['complete_pair'] = alleles.allele.isin(pairs)
    genes = alleles.groupby('gene').agg(n_variants=('allele', 'size'),
                                        any_blb=('coarse', lambda s: bool((s == 'Benign').any())))
    genes['variant_bin'] = genes.n_variants.map(variant_bin)
    genes['stratum'] = genes.variant_bin + '|' + genes.any_blb.map({True: 'BLB', False: 'noBLB'})
    return alleles, genes


def draw(genes, seed=SEED, fraction=FRACTION, forced_held=FORCED_HELD_OUT, forced_train=FORCED_TRAIN):
    missing = (set(forced_held) | set(forced_train)) - set(genes.index)
    if missing:
        raise ValueError(f'Forced genes absent from pool: {sorted(missing)}')
    if set(forced_held) & set(forced_train):
        raise ValueError('A gene cannot be forced both ways')
    rng = np.random.default_rng(seed)
    held, quotas = [], {}
    for stratum in sorted(genes.stratum.unique()):
        members = sorted(genes.index[genes.stratum == stratum])
        forced = [g for g in members if g in forced_held]
        quota = max(math.floor(fraction * len(members) + 0.5), len(forced))
        candidates = [g for g in members if g not in forced_held and g not in forced_train]
        picked = list(rng.choice(candidates, size=quota - len(forced), replace=False)) if quota > len(forced) else []
        held += forced + [str(g) for g in picked]
        quotas[stratum] = {'genes': len(members), 'quota': quota, 'forced': forced}
    return sorted(held), quotas


def hpa_balance(genes, held, coarse=False):
    from prot_loc_benchmark.config import load_hpa_labels
    labels = load_hpa_labels(1.0)
    rows = []
    for gene in genes.index:
        for loc in labels.get(gene, ['(no HPA label)']):
            # Label format: <location>_<GO id>_<organelle>_<compartment>; coarse = compartment.
            rows.append({'gene': gene, 'location': loc.rsplit('_', 1)[-1] if coarse else loc, 'held_out': gene in held})
    frame = pd.DataFrame(rows)
    table = frame.groupby(['location', 'held_out']).gene.nunique().unstack(fill_value=0)
    table.columns = ['train' if not c else 'held_out' for c in table.columns]
    n_held, n_train = len(held), len(genes) - len(held)
    return {loc: {'held_out': int(r.get('held_out', 0)), 'train': int(r.get('train', 0)),
                  'held_out_fraction_of_genes': round(r.get('held_out', 0) / n_held, 4),
                  'train_fraction_of_genes': round(r.get('train', 0) / n_train, 4)}
            for loc, r in table.iterrows()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', type=Path, required=True, help='run 002 output/attempt-001/reports/xgb')
    parser.add_argument('--labels', type=Path, required=True, help='issue-5 localization_labels.csv (L0_author)')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary_path, clinical_path = args.reports / 'allele_summary.parquet', args.reports / 'clinical-alleles.parquet'
    alleles, genes = gene_table(pd.read_parquet(summary_path), pd.read_parquet(clinical_path))
    labels = pd.read_csv(args.labels)
    positives = sorted(labels.loc[labels.L0_author == 1, 'allele'])
    if sorted({a.split('_')[0] for a in positives}) != FORCED_HELD_OUT:
        raise ValueError('Forced held-out genes must be exactly the L0_author-positive genes')
    if set(CONTROL_GENES) & set(genes.index):
        raise ValueError('A control gene is in the variant pool')
    held, quotas = draw(genes)
    train = sorted(set(genes.index) - set(held))
    sub = alleles[alleles.gene.isin(held)]
    seen = alleles[~alleles.gene.isin(held)]

    def counts(frame):
        return {'genes': int(frame.gene.nunique()), 'xgb_alleles_any_available': int(len(frame)),
                'complete_pair_alleles': int(frame.complete_pair.sum()),
                'clinvar_coarse': {k: int(v) for k, v in frame.coarse.fillna('NA').value_counts().sort_index().items()},
                'clinvar_P_LP': int(frame.strict.isin(['Pathogenic', 'Likely pathogenic']).sum()),
                'clinvar_B_LB': int(frame.strict.isin(['Benign', 'Likely benign']).sum()),
                'L0_author_positives': sorted(set(frame.allele) & set(positives))}

    split = {'held_out_genes': held, 'train_genes': train,
             'rule': {'pool': 'genes with >=1 variant in the run 002 XGB T4 any_available cohort (shared by all 9 settings)',
                      'strata': 'scored-variant bin (1 / 2-4 / 5-14 / 15+) x any ClinVar B/LB (coarse_label == Benign) allele',
                      'quota': 'floor(0.2 * n_stratum + 0.5), at least the forced held-out count',
                      'draw': 'numpy default_rng(2026); strata sorted; candidates sorted; rng.choice without replacement',
                      'seed': SEED, 'fraction': FRACTION, 'forced_held_out': FORCED_HELD_OUT,
                      'forced_train': FORCED_TRAIN, 'control_genes_stay_in_training': CONTROL_GENES,
                      'excluded_from_encoder_training_and_validation': 'every cell (reference and every variant) whose Metadata_gene_allele gene symbol (text before the first underscore) is a held-out gene, in T1/T2 (train) and T3 (validation)'}}
    body = {'schema_version': 1, 'issue': 'the analysis repository#3', 'name': 'holdout_genes_v1',
            'declared_before_training': True, 'split': split, 'split_sha256': canonical_sha256(split),
            'inputs': {'allele_summary': {'path': str(summary_path), 'sha256': sha256(summary_path)},
                       'clinical_alleles': {'path': str(clinical_path), 'sha256': sha256(clinical_path)},
                       'labels': {'path': str(args.labels), 'sha256': sha256(args.labels)}},
            'strata': quotas,
            'genes': {g: {'n_variants': int(r.n_variants), 'any_blb': bool(r.any_blb), 'stratum': r.stratum,
                          'held_out': g in held} for g, r in genes.iterrows()},
            'counts': {'held_out': counts(sub), 'train': counts(seen)},
            'hpa_compartment_balance_reliability_ge_1': hpa_balance(genes, set(held), coarse=True),
            'hpa_location_balance_reliability_ge_1': hpa_balance(genes, set(held))}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(body, indent=2, sort_keys=False) + '\n')
    print(json.dumps({'held_out': held, 'split_sha256': body['split_sha256'], 'counts': body['counts']}, indent=1))


if __name__ == '__main__':
    main()
