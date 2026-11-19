#!/usr/bin/env python3
"""Render heldout_comparison.py report.json as Markdown tables (issue #3 comment / evidence)."""
import argparse
import json
from pathlib import Path


def f(x, d=3):
    return 'nan' if x is None or x != x else f'{x:.{d}f}'


def ci(c, d=3):
    return f'[{f(c[0], d)}, {f(c[1], d)}]'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    r = json.loads(a.report.read_text())
    out = [f"Split `{r['split_sha256'][:12]}`; any rule {r['any_rule']}; gene bootstrap {r['n_boot']} (seed {r['seed']}).", '']
    for task, t in r['tasks'].items():
        score = 'AUROC' if task == 'xgb' else 'norm. mAP'
        for cohort in ('complete_pair_any', 'any_available'):
            b = t[cohort]
            out += [f'### {task.upper()} — {cohort}', '',
                    f'| setting | held-out median {score} [95% CI] | held-out hit rate | held-out ClinVar AUROC (P/B) | seen median | seen hit rate | seen ClinVar AUROC |',
                    '|---|---|---|---|---|---|---|']
            h, s = b['held_out'], b['seen']
            for lab, p in h['per_setting'].items():
                q = s['per_setting'][lab]
                out.append(f"| {lab} | {f(p['median'])} {ci(p['median_ci'])} | {f(p['hit_rate'])} | {f(p['clinvar']['auroc'])} ({p['clinvar']['n_P']}/{p['clinvar']['n_B']}) "
                           f"| {f(q['median'])} | {f(q['hit_rate'])} | {f(q['clinvar']['auroc'])} |")
            out += ['', f"Held out: {h['n_alleles']} alleles / {h['n_genes']} genes; seen: {s['n_alleles']} alleles / {s['n_genes']} genes.", '']
            if 'seed_band' in h:
                out.append(f"Seed band ({', '.join(h['seed_band']['seeds'])}): held-out median spread {f(h['seed_band']['median_spread'], 4)}, "
                           f"hit-rate spread {f(h['seed_band']['hit_rate_spread'])}; seen median spread {f(s['seed_band']['median_spread'], 4)}, "
                           f"hit-rate spread {f(s['seed_band']['hit_rate_spread'])}.")
                out.append('')
            for name, hb in h.get('seed_bands', {}).items():
                sb = s.get('seed_bands', {}).get(name, {})
                out.append(f"Seed band {name} ({', '.join(hb['seeds'])}): held-out median spread {f(hb['median_spread'], 4)}, "
                           f"hit-rate spread {f(hb['hit_rate_spread'])}; seen median spread {f(sb.get('median_spread'), 4)}, "
                           f"hit-rate spread {f(sb.get('hit_rate_spread'))}.")
                out.append('')
            out += ['| comparison (a − b) | genes | Δ median [CI] | mean per-allele Δ [CI] | Wilcoxon (gene means) p | Δ hit rate [CI] | McNemar a-only/b-only, p | DiD Δ median [CI] | DiD mean Δ [CI] | DiD Δ hit [CI] |',
                    '|---|---|---|---|---|---|---|---|---|---|']
            for subset in ('held_out', 'seen'):
                for comp, c in b[subset]['comparisons'].items():
                    d = b['difference_in_differences'].get(comp, {}) if subset == 'held_out' else {}
                    did = (f"{f(d['median_difference'])} {ci(d['median_difference_ci'])} | {f(d['mean_delta'])} {ci(d['mean_delta_ci'])} | "
                           f"{f(d['hit_rate_difference'])} {ci(d['hit_rate_difference_ci'])}") if d else ' | | '
                    out.append(f"| {comp} ({subset}) | {c['n_genes']} | {f(c['median_difference'])} {ci(c['median_difference_ci'])} | "
                               f"{f(c['mean_delta'])} {ci(c['mean_delta_ci'])} | {f(c['wilcoxon_gene_mean_delta_p'], 4)} | "
                               f"{f(c['hit_rate_difference'])} {ci(c['hit_rate_difference_ci'])} | {c['mcnemar_only_a']}/{c['mcnemar_only_b']}, {f(c['mcnemar_exact_p'], 4)} | {did} |")
            frac = b.get('fraction_of_finetuned_advantage_over_frozen4ch_retained')
            if frac:
                out += ['', 'Fraction of the fine-tuned (s42) advantage over frozen 4ch retained by the held-out model: ' +
                        ', '.join(f'{k} {f(v, 2)}' for k, v in frac.items())]
            if 'L0_author_positives' in h:
                lp = h['L0_author_positives']
                out += ['', f"L0_author positives in cohort: {len(lp['in_cohort'])}; called: " +
                        ', '.join(f"{k} {len(v)}" for k, v in lp['called'].items())]
            out.append('')
    a.output.write_text('\n'.join(out) + '\n')
    print('\n'.join(out))


if __name__ == '__main__':
    main()
