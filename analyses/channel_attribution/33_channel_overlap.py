#!/usr/bin/env python3
"""Protein-channel attribution of hits (issue #21): GFP-only vs all-channel settings.

For every report (protocol, task), setting pair (default CellProfiler GFP/ALL and
MorphEm ``vit`` GFP/ALL) and cohort, on the cohort's shared alleles:

* overlap.csv: 2x2 GFP hit vs ALL hit, Jaccard, kappa, exact McNemar, shares of
  each setting's hits called by the other, Spearman of the per-allele mean
  scores, all with gene-bootstrap 95% intervals;
* enrichment.csv: per group (both / gfp_only / all_only / neither and the two
  hit sets): gene concentration, ClinVar P/LP share (gene-bootstrap CI and the
  within-gene permutation test of ``gene_balanced``), localization-label positives;
* contrast.csv: GFP-only vs ALL-only P/LP share, pooled and within gene;
* alleles.parquet: the per-allele group assignment; label-positives.csv.

The rule of the ANY cohorts (``any_available``, ``complete_pair_any``) is the
report's ``any_rule`` (``sidak`` under protocol v2, ``lenient`` in run 002);
``complete_pair_all`` is the strict rule. Scores and calls are read, never changed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prot_loc_benchmark.benchmark import channel_overlap as co
from prot_loc_benchmark.benchmark.gene_balanced import gene_from_allele

DEFAULT_PAIRS = [("cellprofiler", "cellprofiler", "GFP", "cellprofiler", "ALL"),
                 ("vit", "vit", "GFP", "vit", "ALL")]
COHORTS = ("complete_pair_any", "complete_pair_all", "any_available")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def clinvar_labels(directory: Path) -> pd.Series:
    """Allele -> 1 (P/LP), 0 (B/LB) from the report's ClinVar coarse labels."""
    table = pd.read_parquet(directory / "clinical-alleles.parquet", columns=["allele", "predictor", "coarse_label"])
    table = table[table.predictor == "clinvar"].drop_duplicates(["allele", "coarse_label"])
    if table.allele.duplicated().any():
        raise ValueError(f"Conflicting ClinVar labels in {directory}")
    table = table[table.coarse_label.isin(["Pathogenic", "Benign"])]
    return table.set_index("allele").coarse_label.eq("Pathogenic").astype(float)


def rule_of(cohort: str, any_rule: str) -> str:
    return "strict" if cohort == "complete_pair_all" else any_rule


def analyse(summary: pd.DataFrame, pair, cohort: str, clinvar: pd.Series, labels: pd.DataFrame,
            label_columns: list[str], *, n_boot: int, n_perm: int, seed: int, extras=()):
    name, rep_a, ch_a, rep_b, ch_b = pair
    data = summary[summary.cohort == cohort]
    a = data[(data.representation == rep_a) & (data.channel == ch_a)].set_index("allele")
    b = data[(data.representation == rep_b) & (data.channel == ch_b)].set_index("allele")
    if a.empty or b.empty:
        return None
    if a.index.duplicated().any() or b.index.duplicated().any():
        raise ValueError("Duplicate alleles within a setting")
    if set(a.index) != set(b.index):
        raise ValueError(f"{name} {cohort}: the two settings do not share the same alleles")
    alleles = np.array(sorted(a.index), dtype=object)
    a, b = a.loc[alleles], b.loc[alleles]
    genes = gene_from_allele(alleles)
    gfp_hit, all_hit = a.hit.to_numpy(bool), b.hit.to_numpy(bool)
    y = clinvar.reindex(alleles).to_numpy(float)
    lab = labels.reindex(alleles)
    label_arrays = {c: lab[c].to_numpy(float) for c in label_columns}
    stats = co.overlap_stats(gfp_hit, all_hit, a.mean_score.to_numpy(), b.mean_score.to_numpy())
    boot = co.overlap_bootstrap(gfp_hit, all_hit, genes, a.mean_score.to_numpy(), b.mean_score.to_numpy(),
                                n_boot=n_boot, seed=seed)["intervals"]
    stats["n_genes"] = len(np.unique(genes))
    for metric, (lo, hi) in boot.items():
        stats[f"{metric}_lo"], stats[f"{metric}_hi"] = lo, hi
    enrichment = co.group_enrichment(gfp_hit, all_hit, genes, y, label_arrays, n_boot=n_boot, n_perm=n_perm, seed=seed)
    contrast = co.group_contrast(gfp_hit, all_hit, genes, y, n_boot=n_boot, n_perm=n_perm, seed=seed)
    groups = co.assign_groups(gfp_hit, all_hit)
    alleles_table = pd.DataFrame({"allele": alleles, "gene": genes, "group": groups, "gfp_hit": gfp_hit,
                                  "all_hit": all_hit, "gfp_score": a.mean_score.to_numpy(),
                                  "all_score": b.mean_score.to_numpy(), "clinvar_plp": y}
                                 | {c: label_arrays[c] for c in label_columns})
    retained = []
    for extra, rep, ch in extras:  # e.g. an ablated setting: which group's hits does it keep?
        e = data[(data.representation == rep) & (data.channel == ch)].set_index("allele")
        if e.empty:
            continue
        if set(e.index) != set(alleles):
            raise ValueError(f"{extra} {cohort}: the extra setting does not share the pair's alleles")
        hit = e.hit.loc[alleles].to_numpy(bool)
        alleles_table[f"hit_{extra}"] = hit
        for group in [*co.GROUPS, *co.HIT_SETS]:
            mask = (groups == group) if group in co.GROUPS else alleles_table[group].to_numpy(bool)
            retained.append({"extra": extra, "setting_extra": f"{rep}:{ch}", "group": group, "n": int(mask.sum()),
                             "n_extra_hits": int(hit[mask].sum()),
                             "extra_hit_share": float(hit[mask].mean()) if mask.any() else np.nan})
    return stats, enrichment, contrast, alleles_table, retained


def fmt(v, digits=2):
    return "–" if v is None or pd.isna(v) else f"{v:.{digits}f}"


def ci(row, key, digits=2):
    return f"{fmt(row[key], digits)} [{fmt(row[key + '_lo'], digits)}, {fmt(row[key + '_hi'], digits)}]"


def pfmt(p):
    return "–" if p is None or pd.isna(p) else ("<0.001" if p < .001 else f"{p:.3f}")


def markdown(overlap: pd.DataFrame, enrichment: pd.DataFrame, contrast: pd.DataFrame, label_columns) -> str:
    lines = ["# Protein-channel attribution of hits (issue #21)", "",
             "GFP = protein-channel-only setting, ALL = all-channel setting, same alleles (shared support).",
             "Intervals: gene bootstrap 95%. McNemar: exact, two-sided.", "",
             "## Overlap", "",
             "| protocol | task | pair | rule | cohort | n | both / GFP-only / ALL-only / neither | GFP rate | ALL rate | "
             "Jaccard | kappa | ALL hits also GFP | GFP hits also ALL | McNemar p | Spearman (scores) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in overlap.iterrows():
        lines.append(f"| {r.protocol} | {r.task} | {r.pair} | {r.rule} | {r.cohort} | {r.n} | "
                     f"{r.n_both} / {r.n_gfp_only} / {r.n_all_only} / {r.n_neither} | {fmt(r.gfp_rate)} | {fmt(r.all_rate)} | "
                     f"{ci(r, 'jaccard')} | {ci(r, 'kappa')} | {ci(r, 'all_hits_in_gfp')} | {ci(r, 'gfp_hits_in_all')} | "
                     f"{pfmt(r.mcnemar_p)} | {ci(r, 'spearman')} |")
    lines += ["", "## ClinVar P/LP share and label positives by group", "",
              "P/LP share among P/LP + B/LB alleles of the group. Within-gene: Mantel-Haenszel OR of P/LP for "
              "group members vs other alleles of the same gene, one-sided (greater) permutation p, labels "
              "permuted within gene.", "",
              "| protocol | task | pair | rule | cohort | group | n (genes, eff.) | top gene | P/LP / labelled | P/LP share | "
              "within-gene OR (p) | " + " | ".join(f"{c} +/labelled" for c in label_columns) + " |",
              "|---|---|---|---|---|---|---|---|---|---|---|" + "---|" * len(label_columns)]
    for _, r in enrichment.iterrows():
        lab = " | ".join(f"{int(r[c + '_positives'])}/{int(r[c + '_labelled'])}" for c in label_columns)
        within = "–" if pd.isna(r.get("within_MH_OR")) else f"{fmt(r.within_MH_OR)} ({pfmt(r.within_perm_p_greater)})"
        lines.append(f"| {r.protocol} | {r.task} | {r.pair} | {r.rule} | {r.cohort} | {r.group} | {r.n} "
                     f"({r.n_genes}, {fmt(r.get('effective_n_genes'), 1)}) | {r.get('top_gene', '–')} | "
                     f"{int(r.clinvar_plp)}/{int(r.clinvar_labelled)} | {ci(r, 'plp_share')} | {within} | {lab} |")
    lines += ["", "## GFP-only vs ALL-only (ClinVar P/LP share)", "",
              "| protocol | task | pair | rule | cohort | GFP-only P/LP | ALL-only P/LP | difference [CI] | Fisher p | "
              "within-gene OR (informative genes) | p GFP-only > | p ALL-only > |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in contrast.iterrows():
        lines.append(f"| {r.protocol} | {r.task} | {r.pair} | {r.rule} | {r.cohort} | "
                     f"{r.gfp_only_plp}/{r.gfp_only_labelled} ({fmt(r.gfp_only_plp_share)}) | "
                     f"{r.all_only_plp}/{r.all_only_labelled} ({fmt(r.all_only_plp_share)}) | "
                     f"{ci(r, 'plp_share_difference')} | {pfmt(r.fisher_p)} | "
                     f"{fmt(r.get('within_MH_OR_gfp_only'))} ({r.get('within_informative_genes', '–')}) | "
                     f"{pfmt(r.get('within_perm_p_gfp_only_greater'))} | {pfmt(r.get('within_perm_p_all_only_greater'))} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", nargs=3, action="append", required=True, metavar=("PROTOCOL", "TASK", "DIR"),
                    help="Protocol label (e.g. v2), task (xgb/pa) and a hit-cohort report directory")
    ap.add_argument("--pair", nargs=5, action="append", metavar=("NAME", "REP_GFP", "CH_GFP", "REP_ALL", "CH_ALL"),
                    help="Setting pair; default: CellProfiler and vit GFP vs ALL")
    ap.add_argument("--cohorts", nargs="+", default=list(COHORTS))
    ap.add_argument("--extra", nargs=3, action="append", default=[], metavar=("NAME", "REP", "CH"),
                    help="Another setting of the same report (e.g. an ablation): its hit share per group -> extra.csv")
    ap.add_argument("--labels", type=Path, required=True, help="localization_labels.csv (#5)")
    ap.add_argument("--label-columns", nargs="+", default=["L0_author", "L1_text_major_change"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    pairs = [tuple(p) for p in args.pair] if args.pair else DEFAULT_PAIRS
    labels = pd.read_csv(args.labels)
    if labels.allele.duplicated().any():
        raise ValueError("Duplicate alleles in the label table")
    labels = labels.set_index("allele")
    missing = set(args.label_columns) - set(labels.columns)
    if missing:
        raise ValueError(f"Missing label columns: {sorted(missing)}")
    inputs = {str(args.labels): sha256(args.labels)}
    overlap, enrichment, contrast, alleles, extra = [], [], [], [], []
    for protocol, task, directory in args.report:
        directory = Path(directory)
        report = json.loads((directory / "report.json").read_text())
        any_rule = report.get("details", {}).get("any_rule", "lenient")
        for name in ["allele_summary.parquet", "clinical-alleles.parquet", "report.json"]:
            inputs[str(directory / name)] = sha256(directory / name)
        summary = pd.read_parquet(directory / "allele_summary.parquet")
        clinvar = clinvar_labels(directory)
        for pair in pairs:
            for cohort in args.cohorts:
                result = analyse(summary, pair, cohort, clinvar, labels, args.label_columns,
                                 n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed, extras=args.extra)
                if result is None:
                    continue
                key = {"protocol": protocol, "task": task, "pair": pair[0], "rule": rule_of(cohort, any_rule),
                       "cohort": cohort, "setting_gfp": f"{pair[1]}:{pair[2]}", "setting_all": f"{pair[3]}:{pair[4]}"}
                stats, groups, versus, table, retained = result
                extra += [key | row for row in retained]
                overlap.append(key | stats)
                enrichment += [key | row for row in groups]
                contrast.append(key | versus)
                alleles.append(table.assign(**key))
    if not overlap:
        raise ValueError("No setting pair found in the reports")
    overlap, enrichment, contrast = pd.DataFrame(overlap), pd.DataFrame(enrichment), pd.DataFrame(contrast)
    alleles = pd.concat(alleles, ignore_index=True)
    args.output.mkdir(parents=True)
    overlap.to_csv(args.output / "overlap.csv", index=False)
    enrichment.to_csv(args.output / "enrichment.csv", index=False)
    contrast.to_csv(args.output / "contrast.csv", index=False)
    alleles.to_parquet(args.output / "alleles.parquet", index=False)
    if extra:
        pd.DataFrame(extra).to_csv(args.output / "extra.csv", index=False)
    positives = alleles[(alleles[args.label_columns] == 1).any(axis=1)]
    positives.to_csv(args.output / "label-positives.csv", index=False)
    (args.output / "summary.md").write_text(markdown(overlap, enrichment[enrichment.group.isin(
        [*co.GROUPS, "all"])], contrast, args.label_columns))
    (args.output / "run.json").write_text(json.dumps({
        "issue": 21, "pairs": pairs, "cohorts": args.cohorts, "label_columns": args.label_columns,
        "extra": args.extra, "n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed, "inputs_sha256": inputs,
        "clinvar": "coarse_label Pathogenic (P/LP) vs Benign (B/LB) of predictor clinvar; others unlabelled",
        "rule": "ANY cohorts use the report's any_rule; complete_pair_all is the strict rule",
    }, indent=2))


if __name__ == "__main__":
    main()
