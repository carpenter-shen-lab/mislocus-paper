#!/usr/bin/env python3
"""Score and hit-call agreement with external localization labels (reviewer xUqL Q1).

For each completed hit-cohort report (``allele_summary.parquet``), each setting,
cohort and label tier: n positive/negative and genes, AUROC and AP with a
gene-clustered bootstrap 95% CI, a label-permutation p-value, Mann-Whitney U
with BH across settings, and precision/recall/specificity/F1 of the calibrated
hit calls with bootstrap CIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from prot_loc_benchmark.benchmark.label_metrics import label_metrics_table


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fmt(v, lo=None, hi=None):
    if v is None or pd.isna(v):
        return "–"
    s = f"{v:.2f}"
    return s + (f" [{lo:.2f}–{hi:.2f}]" if lo is not None and pd.notna(lo) and hi is not None and pd.notna(hi) else "")


def pfmt(p):
    if p is None or pd.isna(p):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def markdown(table: pd.DataFrame, cohort: str, tier: str) -> str:
    t = table[(table.cohort == cohort) & (table.tier == tier)]
    lines = [f"### {tier}, cohort `{cohort}`", "",
             "| Task | Setting | n (+/−), genes (+) | AUROC [95% CI] | AP [95% CI] (baseline) | perm p | Hits on + (recall) | Precision | Specificity |",
             "|---|---|---|---|---|---|---|---|---|"]
    for _, r in t.sort_values(["task", "AUROC"], ascending=[False, False]).iterrows():
        lines.append(f"| {r.task} | {r.representation}:{r.channel} | {r.n_pos}/{r.n_neg}, {r.n_genes} ({r.n_pos_genes}) | "
                     f"{fmt(r.get('AUROC'), r.get('AUROC_lo'), r.get('AUROC_hi'))} | {fmt(r.get('AP'), r.get('AP_lo'), r.get('AP_hi'))} ({fmt(r.prevalence)}) | "
                     f"{pfmt(r.get('AUROC_perm_p'))} |{r.TP}/{r.n_pos} ({fmt(r.recall)}) | {fmt(r.precision, r.get('precision_lo'), r.get('precision_hi'))} | {fmt(r.specificity)} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", type=Path, required=True, help="localization_labels.csv from 30_build_localization_labels.py")
    ap.add_argument("--report", nargs=2, action="append", metavar=("TASK", "DIR"), required=True,
                    help="Task name and a completed hit-cohort report directory containing allele_summary.parquet")
    ap.add_argument("--tiers", nargs="+", default=["L0_author", "L0L1_combined", "L1_text_major_change", "L2_legacy"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    labels = pd.read_csv(args.labels)
    tiers = [t for t in args.tiers if t in labels.columns]
    tables, inputs = [], {}
    for task, d in args.report:
        path = Path(d) / "allele_summary.parquet"
        inputs[f"{task}:{path}"] = sha256(path)
        rj = Path(d) / "report.json"
        if rj.exists():
            inputs[f"{task}:{rj}"] = sha256(rj)
        tables.append(label_metrics_table(pd.read_parquet(path), labels, tiers, task,
                                          n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed))
    table = pd.concat(tables, ignore_index=True)
    args.output.mkdir(parents=True)
    table.to_csv(args.output / "label-metrics.csv", index=False)
    md = ["# Agreement with Lacoste et al. 2024 localization labels", "",
          "AUROC/AP use the allele mean score; hits are the calibrated hit calls of each cohort. "
          "CIs: gene-clustered bootstrap. perm p: one-sided label-permutation p for AUROC.", ""]
    for tier in tiers:
        for cohort in sorted(table.cohort.unique()):
            md.append(markdown(table, cohort, tier))
    (args.output / "label-metrics.md").write_text("\n".join(md))
    receipt = {"labels_sha256": sha256(args.labels), "inputs_sha256": inputs, "tiers": tiers,
               "n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed,
               "outputs_sha256": {n: sha256(args.output / n) for n in ["label-metrics.csv", "label-metrics.md"]}}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=1))


if __name__ == "__main__":
    main()
