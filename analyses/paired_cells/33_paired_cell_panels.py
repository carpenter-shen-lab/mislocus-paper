#!/usr/bin/env python3
"""Paired reference/variant single-cell panels for author-labelled alleles (issue #20).

Inputs are a completed XGB hit-cohort report (``22_report_clinical.py``: its
``batch_audit.parquet`` defines the retained batches and its input
declarations locate each batch's ``scores``/``controls``/``predictions``),
optionally an external allele-call table (e.g. #6's Sidak calls for protocol
v1, whose report predates the Sidak rule), the frozen localization labels, and
the released 128x128 crops.

1. Calls: Sidak any-batch hits of one setting and cohort. Per retained batch the
   Sidak threshold (control quantile at (1 - alpha)^(1/k), native method) is
   recomputed from the batch's control table; its k=1 value must equal the
   producer p95 and the any-batch rule must reproduce every allele call.
2. Selection: alleles with a label are put in TP/FP/FN/TN; ``--per-cell``
   alleles per cell are drawn with ``--seed``, preferring distinct genes.
3. Cells: for every retained batch, the allele's T4 test classifier (first by
   id if several) gives the reference (Label 1) and variant (Label 0) test
   wells of one T4 plate; crops are joined to exactly those predicted cells
   and ``--k`` cells per well are drawn (seeded by seed, batch, allele, well).
4. Display: per allele, one 1st-99.5th percentile window per channel over all
   displayed cells (reference and variant, all batches). Main figure GFP
   grayscale; supplement DNA blue / GFP green / AGP magenta.
4b. All labelled alleles (``--all-labelled``): every labelled allele of the
   cohort, mislocalized first, then by gene; one row per allele showing its
   representative batch (most T4 test cells, ref + var; ties to the first
   batch by name), paged ``--rows-per-page`` rows per file, plus every positive
   with all its retained batches. Cells and windows are the same draw as above.
5. Blinded set (optional): Sidak hits on label-0 alleles (up to
   ``--blind-hits``), ``--blind-nonhits`` label-0 non-hits and every TP, in a
   random order with a random reference side per item and no labels. The key
   goes to ``--blind-key`` (must be outside the panel folder).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

CONFUSION = {(1, True): "TP", (0, True): "FP", (1, False): "FN", (0, False): "TN"}


def batch_short(batch: str) -> str:
    return "B" + batch.rsplit("_", 1)[-1]


AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G", "His": "H", "Ile": "I",
       "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S", "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
       "Ter": "*"}


def allele_short(allele: str) -> str:
    """PMP22_Cys109Arg -> PMP22 C109R (one-letter amino acids); other names unchanged except '_' -> ' '."""
    gene, _, change = allele.partition("_")
    m = re.fullmatch(r"([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|\*)", change)
    if not m:
        return allele.replace("_", " ")
    return f"{gene} {AA3.get(m.group(1), m.group(1))}{m.group(2)}{AA3.get(m.group(3), m.group(3))}"


def plate_short(plate: str) -> str:
    """Plate name without its leading acquisition date, e.g. B7A1R1_P3T4."""
    return re.sub(r"^\d{4}[_-]?\d{2}[_-]?\d{2}_", "", plate)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, required=True, help="Completed XGB report directory")
    parser.add_argument("--calls", type=Path, help="External allele calls (parquet); default: the report's own")
    parser.add_argument("--condition", help="Value of the calls table's 'condition' column to keep")
    parser.add_argument("--protocol", required=True, help="Tag shown on the figures, e.g. v1 or v2")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--label-tier", default="L0_author")
    parser.add_argument("--crops", type=Path, required=True)
    parser.add_argument("--representation", default="subcell_finetuned_vit")
    parser.add_argument("--channel", default="EMBED")
    parser.add_argument("--cohort", default="any_available")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--per-cell", type=int, default=2)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--timepoint", default="T4")
    parser.add_argument("--min-join-rate", type=float, default=0.99)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--provisional", action="store_true", help="Mark figures provisional")
    parser.add_argument("--paper", action="store_true",
                        help="With --all-labelled: also write the paper version of the positives figure "
                             "(paired-cells-paper-gfp): same cells, crops and windows, no title banner, no plate IDs or "
                             "confusion prefix, larger row labels ('PMP22 C109R', author phenotype, 'B7 AUROC ... / thr ... HIT')")
    parser.add_argument("--paper-display", nargs="+", choices=("shared", "percell", "gamma"), default=["shared"],
                        help="With --paper: display rules to draw. shared (default): the shared per-allele 1-99.5%% window "
                             "(paired-cells-paper-gfp). percell: each crop its own 1-99.5%% window, the blinded-scoring rule "
                             "(paired-cells-paper-gfp-percell). gamma: the shared window with gamma --gamma "
                             "(paired-cells-paper-gfp-gamma). Any rule other than shared also writes "
                             "paired-cells-paper-crops.csv (per-crop percentiles) and paired-cells-paper-gfp-ratio.csv "
                             "(variant/reference mean GFP over all test cells of the displayed batches).")
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--percell-floor-factor", type=float,
                        help="percell: a crop whose 99.5th percentile is below this factor times the allele background "
                             "(the 1st percentile of the shared window, i.e. its low end) keeps the shared window")
    parser.add_argument("--all-labelled", action="store_true",
                        help="Also draw every labelled allele (one representative batch each, paged) and every "
                             "positive with all its batches")
    parser.add_argument("--rows-per-page", type=int, default=16)
    parser.add_argument("--blind-panels", type=Path)
    parser.add_argument("--blind-key", type=Path)
    parser.add_argument("--blind-hits", type=int, default=24)
    parser.add_argument("--blind-nonhits", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        os.environ.setdefault(name, "1")
    if args.output.exists():
        raise FileExistsError(args.output)
    if (args.blind_panels is None) != (args.blind_key is None):
        raise ValueError("Give both --blind-panels and --blind-key, or neither")
    if args.blind_panels is not None:
        if args.blind_panels.exists() or args.blind_key.exists():
            raise FileExistsError("Blinded outputs exist")
        panels, key = args.blind_panels.resolve(), args.blind_key.resolve()
        out = args.output.resolve()
        if key.is_relative_to(panels) or key.is_relative_to(out) or panels.is_relative_to(out):
            raise ValueError("The blinded key and panels must be outside the figure folder, and apart")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl
    from prot_loc_benchmark.benchmark.hits import control_thresholds, sidak_percentile
    from prot_loc_benchmark.viz import cells as vc
    from prot_loc_benchmark.workflows.features import save_json, sha256

    inputs: dict[str, str] = {}

    def track(path: Path) -> Path:
        inputs[str(path.resolve())] = sha256(path)
        return path

    # ── 1. Calls and per-batch Sidak thresholds ──────────────────────────────
    receipt = json.loads(track(args.report / "report.json").read_text())
    if receipt.get("status") != "complete" or receipt["details"]["task"] != "xgb":
        raise ValueError(f"{args.report}: not a completed XGB report")
    setting = (pl.col("representation") == args.representation) & (pl.col("channel") == args.channel)
    summary = pl.read_parquet(track(args.report / "allele_summary.parquet")).filter(
        setting & (pl.col("cohort") == args.cohort))
    if args.calls is None:
        if receipt["details"].get("any_rule", "lenient") != "sidak":
            raise ValueError("The report is not under the Sidak rule; pass --calls")
        calls = summary.select("allele", "hit", "n_batches")
    else:
        table = pl.read_parquet(track(args.calls)).filter(setting & (pl.col("cohort") == args.cohort))
        if args.condition is not None:
            table = table.filter(pl.col("condition") == args.condition)
        if table["allele"].is_duplicated().any():
            raise ValueError("Calls are not unique per allele; pass --condition")
        calls = table.select("allele", "hit").join(summary.select("allele", "n_batches"), on="allele", how="full",
                                                   coalesce=True)
        if calls["hit"].null_count() or calls["n_batches"].null_count():
            raise ValueError("External calls and the report's cohort cover different alleles")
    audit = pl.read_parquet(track(args.report / "batch_audit.parquet")).filter(setting & pl.col("shared"))
    rows = audit.select("batch", "allele", "score", "threshold", "pair_id").join(calls, on="allele", how="inner")
    k_check = rows.group_by("allele").agg(pl.len().alias("n"), pl.col("n_batches").first())
    if k_check.filter(pl.col("n") != pl.col("n_batches")).height or rows["allele"].n_unique() != calls.height:
        raise ValueError("Retained batches of the audit do not match the cohort's n_batches")

    declared = {d["batch"]: Path(d["file"]).parent for d in receipt["input_declarations"]
                if d["model"] == args.representation}
    controls = []
    for batch in sorted(rows["batch"].unique()):
        directory = declared[batch]
        evaluation = json.loads((directory / "evaluation.json").read_text())
        for name in ["controls.parquet", "predictions.parquet", "classifier-metrics.parquet"]:
            track(directory / name)
            digest = inputs[str((directory / name).resolve())]
            expected = evaluation.get("outputs_sha256", {}).get(name)
            if expected is not None and expected != digest:
                raise ValueError(f"Changed evaluator output: {directory / name}")
        controls.append(pl.read_parquet(directory / "controls.parquet").filter(setting))
    ks = sorted(set(rows["n_batches"].to_list()) | {1})
    thresholds = control_thresholds(controls, "xgb", {k: sidak_percentile(k, args.alpha) for k in ks})
    p95 = thresholds.filter(pl.col("k") == 1).select("batch", pl.col("threshold_k").alias("p95"))
    rows = rows.join(thresholds.select("batch", pl.col("k").alias("n_batches"), "threshold_k", "percentile"),
                     on=["batch", "n_batches"], how="left").join(p95, on="batch", how="left")
    if rows["threshold_k"].null_count() or rows.filter(pl.col("p95") != pl.col("threshold")).height:
        raise ValueError("Control quantiles do not reproduce the producer p95")
    rows = rows.with_columns(batch_hit=pl.col("score") > pl.col("threshold_k"))
    again = rows.group_by("allele").agg(pl.col("batch_hit").any().alias("rehit"), pl.col("hit").first())
    mismatch = again.filter(pl.col("rehit") != pl.col("hit"))
    if mismatch.height:
        raise ValueError(f"Sidak recomputation disagrees with {mismatch.height} calls: {mismatch['allele'].to_list()[:5]}")

    # ── 2. Labels and selection ──────────────────────────────────────────────
    labels = pl.read_csv(track(args.labels), infer_schema_length=None).filter(pl.col(args.label_tier).is_not_null())
    labelled = calls.join(labels.select("allele", "gene", pl.col(args.label_tier).cast(pl.Int64).alias("label"),
                                        "author_phenotype"), on="allele", how="inner")
    labelled = labelled.with_columns(confusion=pl.struct("label", "hit").map_elements(
        lambda s: CONFUSION[(s["label"], bool(s["hit"]))], return_dtype=pl.String))
    counts = {c: int((labelled["confusion"] == c).sum()) for c in ["TP", "FP", "FN", "TN"]}
    selected = vc.select_per_cell(labelled, args.per_cell, args.seed)
    short = {c: [a for a in selected.filter(pl.col("confusion") == c)["allele"]] for c in counts}
    print("confusion counts:", counts, "selected:", short, flush=True)

    # ── 3. Cells ─────────────────────────────────────────────────────────────
    pred_cache: dict[str, pl.LazyFrame] = {}
    metrics_cache: dict[str, pl.DataFrame] = {}

    extra_displays = [d for d in args.paper_display if d != "shared"] if args.paper else []

    def batch_cells(allele: str, gene: str, batch: str) -> dict:
        directory = declared[batch]
        if batch not in metrics_cache:
            metrics_cache[batch] = pl.read_parquet(directory / "classifier-metrics.parquet").filter(
                ~pl.col("is_control"))
            pred_cache[batch] = pl.scan_parquet(directory / "predictions.parquet")
        metrics = metrics_cache[batch].filter(pl.col("allele_var") == allele).sort("classifier_id")
        if not metrics.height:
            raise ValueError(f"No classifier for {allele} in {batch}")
        clf = metrics.row(0, named=True)
        if clf["test_plates"].count(",") or not clf["test_plates"].endswith(args.timepoint):
            raise ValueError(f"{clf['classifier_id']}: test plates {clf['test_plates']} are not one {args.timepoint} plate")
        test = pred_cache[batch].filter(pl.col("classifier_id") == clf["classifier_id"]).collect()
        if test["Metadata_Plate"].n_unique() != 1:
            raise ValueError(f"{clf['classifier_id']}: test cells span several plates")
        out = {"classifier_id": clf["classifier_id"], "n_classifiers": metrics.height, "plate": test["Metadata_Plate"][0],
               "classifier_auroc": clf["auroc"]}
        for side, folder, label in (("ref", gene, 1), ("var", allele, 0)):
            cells = test.filter(pl.col("Label") == label)
            # Normally one well per side; replicate wells on the test plate are pooled and drawn from jointly.
            wells = ["+".join(sorted(cells["Metadata_well_position"].unique()))]
            crops, meta = vc.load_allele_crops(args.crops, batch, folder)
            meta = meta.filter(pl.col("Metadata_Plate").str.ends_with(args.timepoint))
            joined, rate = vc.join_test_cells(meta, cells.select(*vc.CELL_KEY.values(), "Prediction"))
            if rate < args.min_join_rate:
                raise ValueError(f"{batch}/{folder}: join rate {rate:.3f} < {args.min_join_rate}")
            drawn = vc.sample_cells(joined, args.k, args.seed, batch, allele, side, wells[0])
            index = drawn["crop_index"].to_numpy()
            out[side] = {"well": wells[0], "n_test": cells.height, "join_rate": rate, "cells": drawn,
                         "crops": {ch: np.asarray(crops[ch][index]) for ch in vc.CHANNELS}}
            if extra_displays:
                # mean GFP of every joined test cell of this side (whole 128x128 crop), for the brightness ratio
                every = np.sort(joined["crop_index"].to_numpy())
                out[side]["gfp_means"] = np.asarray(crops["gfp"][every], dtype=np.float64).mean(axis=(1, 2))
        return out

    built_cache: dict[str, list[dict]] = {}

    def allele_rows(allele: str, gene: str) -> list[dict]:
        """Every retained batch of an allele, with one shared per-channel window (cached: same draw everywhere)."""
        if allele in built_cache:
            return built_cache[allele]
        part = rows.filter(pl.col("allele") == allele).sort("batch")
        built = []
        for r in part.iter_rows(named=True):
            built.append({**r, "gene": gene, **batch_cells(allele, gene, r["batch"])})
        windows = {ch: vc.display_window([b[s]["crops"][ch] for b in built for s in ("ref", "var")])
                   for ch in vc.CHANNELS}
        for b in built:
            b["windows"] = windows
        built_cache[allele] = built
        return built

    def row_text(s: dict, b: dict, first: bool, built: list[dict], *, verbose_label: bool = False) -> str:
        phenotype = s["author_phenotype"] if s["author_phenotype"] else "no change"
        if verbose_label:
            phenotype = ("mislocalized: " if s["label"] == 1 else "not mislocalized: ") + phenotype
        hits = sum(x["batch_hit"] for x in built)
        head = (f"{s['confusion']}  {s['allele']}  ({hits}/{len(built)} batches hit)\nauthor: {phenotype}"
                if first else "\n")
        return (f"{head}\n{batch_short(b['batch'])} {plate_short(b['plate'])}  AUROC {b['score']:.3f}"
                f" / thr {b['threshold_k']:.3f}{'  HIT' if b['batch_hit'] else ''}")

    def figure_row(s: dict, b: dict, first: bool, built: list[dict], **kw) -> dict:
        return {"left": b["ref"]["crops"], "right": b["var"]["crops"], "windows": b["windows"],
                "label": row_text(s, b, first, built, **kw), "group": s["allele"]}

    figure_rows, table_rows, cell_rows = [], [], []
    for s in selected.iter_rows(named=True):
        built = allele_rows(s["allele"], s["gene"])
        hits = sum(b["batch_hit"] for b in built)
        for i, b in enumerate(built):
            figure_rows.append(figure_row(s, b, i == 0, built))
            table_rows.append({
                "confusion": s["confusion"], "pick": s["pick"], "allele": s["allele"], "gene": s["gene"],
                "label": s["label"], "author_phenotype": s["author_phenotype"], "hit": s["hit"],
                "k_batches": s["n_batches"], "batches_hit": hits, "batch": b["batch"], "plate": b["plate"],
                "classifier_id": b["classifier_id"], "n_classifiers_in_batch": b["n_classifiers"],
                "auroc": b["score"], "sidak_threshold": b["threshold_k"], "sidak_percentile": b["percentile"],
                "p95_threshold": b["p95"], "batch_hit": b["batch_hit"],
                "ref_well": b["ref"]["well"], "var_well": b["var"]["well"],
                "ref_test_cells": b["ref"]["n_test"], "var_test_cells": b["var"]["n_test"],
                "ref_join_rate": b["ref"]["join_rate"], "var_join_rate": b["var"]["join_rate"],
                **{f"window_{ch}_lo": b["windows"][ch][0] for ch in vc.CHANNELS},
                **{f"window_{ch}_hi": b["windows"][ch][1] for ch in vc.CHANNELS},
            })
            for side in ("ref", "var"):
                for c in b[side]["cells"].iter_rows(named=True):
                    cell_rows.append({"allele": s["allele"], "batch": b["batch"], "side": side,
                                      "Metadata_CellID": c["Metadata_CellID"], "crop_index": c["crop_index"],
                                      "Prediction": c["Prediction"]})

    args.output.mkdir(parents=True)
    figures = args.output / "figures"
    figures.mkdir()
    status = "PROVISIONAL " if args.provisional else ""
    title = (f"{status}Protocol {args.protocol} Sidak any-batch calls, {args.representation}/{args.channel}, "
             f"cohort {args.cohort}; labels {args.label_tier} (TP {counts['TP']}, FP {counts['FP']}, FN {counts['FN']}, "
             f"TN {counts['TN']}); {args.k} random {args.timepoint} test cells per well, seed {args.seed}; "
             "shared per-allele 1-99.5% window")
    stem = f"paired-cells-{args.protocol}"
    for mode, name in (("gfp", stem + "-gfp"), ("composite", stem + "-composite")):
        fig = vc.paired_panel_figure(figure_rows, mode, title=title + ("" if mode == "gfp" else
                                     "; DNA blue, GFP green, AGP magenta"), group_key="group")
        for ext in ("png", "pdf"):
            fig.savefig(figures / f"{name}.{ext}", dpi=args.dpi)
        plt.close(fig)
    pl.DataFrame(table_rows).write_csv(args.output / "selection.csv")
    pl.DataFrame(cell_rows).write_csv(args.output / "displayed-cells.csv")
    labelled.sort("confusion", "allele").write_csv(args.output / "labelled-calls.csv")
    manifest = {
        "schema_version": 1, "issue": 20, "protocol": args.protocol, "provisional": args.provisional,
        "representation": args.representation, "channel": args.channel, "cohort": args.cohort,
        "rule": "sidak", "alpha": args.alpha, "label_tier": args.label_tier, "condition": args.condition,
        "seed": args.seed, "per_cell": args.per_cell, "k_cells_per_well": args.k, "timepoint": args.timepoint,
        "window_percentiles": list(vc.WINDOW_PERCENTILES), "confusion_counts": counts, "selected": short,
        "sidak_recomputation": "per-batch thresholds recomputed from control tables reproduce all calls",
        "n_alleles_called": calls.height, "inputs_sha256": inputs,
    }

    # ── 4b. Every labelled allele ────────────────────────────────────────────
    if args.all_labelled:
        ordered = labelled.sort(pl.col("label"), "gene", "allele", descending=[True, False, False])
        overview, positives, reps = [], [], []
        for s in ordered.iter_rows(named=True):
            built = allele_rows(s["allele"], s["gene"])
            # Pre-declared representative batch: most T4 test cells (ref + var), ties to the first batch by name.
            rep = min(built, key=lambda b: (-(b["ref"]["n_test"] + b["var"]["n_test"]), b["batch"]))
            overview.append(figure_row(s, rep, True, built, verbose_label=True))
            if s["label"] == 1:
                positives += [figure_row(s, b, i == 0, built, verbose_label=True) for i, b in enumerate(built)]
            reps.append({"label": s["label"], "gene": s["gene"], "allele": s["allele"], "confusion": s["confusion"],
                         "author_phenotype": s["author_phenotype"], "hit": s["hit"], "k_batches": len(built),
                         "batches_hit": sum(b["batch_hit"] for b in built), "representative_batch": rep["batch"],
                         "plate": rep["plate"], "auroc": rep["score"], "sidak_threshold": rep["threshold_k"],
                         "batch_hit": rep["batch_hit"], "ref_test_cells": rep["ref"]["n_test"],
                         "var_test_cells": rep["var"]["n_test"],
                         "all_batches": ";".join(f"{batch_short(b['batch'])}:{b['score']:.3f}/{b['threshold_k']:.3f}"
                                                 for b in built)})
        n_pos = int((ordered["label"] == 1).sum())
        base = (f"{status}All {args.label_tier}-labelled alleles ({n_pos} mislocalized, {ordered.height - n_pos} not), "
                f"protocol {args.protocol} Sidak calls, {args.representation}; one representative batch per allele "
                f"(most {args.timepoint} test cells); {args.k} random cells per well, seed {args.seed}; GFP, "
                "shared per-allele 1-99.5% window")
        pages = [overview[i:i + args.rows_per_page] for i in range(0, len(overview), args.rows_per_page)]
        for p, page in enumerate(pages, start=1):
            fig = vc.paired_panel_figure(page, "gfp", title=f"{base} (page {p}/{len(pages)})", group_key="group")
            for ext in ("png", "pdf"):
                fig.savefig(figures / f"all-labelled-{args.protocol}-gfp-p{p}.{ext}", dpi=args.dpi)
            plt.close(fig)
        fig = vc.paired_panel_figure(
            positives, "gfp", group_key="group",
            title=f"{status}All {n_pos} {args.label_tier} mislocalized alleles, every retained batch; protocol "
                  f"{args.protocol} Sidak calls, {args.representation}; {args.k} random {args.timepoint} test cells per "
                  f"well, seed {args.seed}; GFP, shared per-allele 1-99.5% window")
        for ext in ("png", "pdf"):
            fig.savefig(figures / f"all-labelled-positives-all-batches-{args.protocol}-gfp.{ext}", dpi=args.dpi)
        plt.close(fig)
        if args.paper:
            # paper version (issue #39): the same rows (cells, crops, windows) with plain labels and no title banner
            def paper_label(s: dict, b: dict, first: bool) -> str:
                phenotype = s["author_phenotype"].replace(">", " → ") if s["author_phenotype"] else "no change"
                head = f"{allele_short(s['allele'])}\n{phenotype}" if first else "\n"
                return (f"{head}\n{batch_short(b['batch'])}  AUROC {b['score']:.3f} / thr {b['threshold_k']:.3f}"
                        f"{'  HIT' if b['batch_hit'] else ''}")
            paper_rows = []
            for s in ordered.filter(pl.col("label") == 1).iter_rows(named=True):
                built = allele_rows(s["allele"], s["gene"])
                for i, b in enumerate(built):
                    row = figure_row(s, b, i == 0, built)
                    row["label"] = paper_label(s, b, i == 0)
                    paper_rows.append(row)
            assert len(paper_rows) == len(positives)
            # same draw: allele_rows is cached, so the paper rows hold the very crops and windows of the positives figure
            assert all(a["left"] is p["left"] and a["right"] is p["right"] and a["windows"] is p["windows"]
                       for a, p in zip(paper_rows, positives))
            for display in args.paper_display:
                fig = vc.paired_panel_figure(paper_rows, "gfp", group_key="group", label_width=2.6, label_fontsize=8.5,
                                             label_family="sans-serif", header_fontsize=11, display=display,
                                             gamma=args.gamma, floor_factor=args.percell_floor_factor)
                suffix = "" if display == "shared" else f"-{display}"
                for ext in ("png", "pdf"):
                    fig.savefig(figures / f"paired-cells-paper-gfp{suffix}.{ext}", dpi=args.dpi)
                plt.close(fig)
            if extra_displays:
                crop_rows, ratio_rows = [], []
                for s in ordered.filter(pl.col("label") == 1).iter_rows(named=True):
                    built = allele_rows(s["allele"], s["gene"])
                    lo, hi = built[0]["windows"]["gfp"]
                    for r_i, b in enumerate(built):
                        for side in ("ref", "var"):
                            for j, img in enumerate(b[side]["crops"]["gfp"]):
                                p1, p995 = np.percentile(np.asarray(img, dtype=np.float64), vc.WINDOW_PERCENTILES)
                                crop_rows.append({
                                    "allele": s["allele"], "batch": b["batch"], "side": side, "cell": j,
                                    "p1": p1, "p99_5": p995, "mean": float(np.mean(img)), "window_lo": lo, "window_hi": hi,
                                    "frac_saturated_shared": float(np.mean(np.asarray(img) >= hi)),
                                    "floored": bool(args.percell_floor_factor is not None and p995 < args.percell_floor_factor * lo)})
                    ref = np.concatenate([b["ref"]["gfp_means"] for b in built])
                    var = np.concatenate([b["var"]["gfp_means"] for b in built])
                    ratio_rows.append({"allele": s["allele"], "batches": ";".join(b["batch"] for b in built),
                                       "ref_cells": ref.size, "var_cells": var.size, "ref_mean_gfp": ref.mean(),
                                       "var_mean_gfp": var.mean(), "ratio_var_ref": var.mean() / ref.mean(),
                                       "ratio_of_batch_medians": float(np.median([np.median(b["var"]["gfp_means"]) /
                                                                                   np.median(b["ref"]["gfp_means"]) for b in built]))})
                pl.DataFrame(crop_rows).write_csv(args.output / "paired-cells-paper-crops.csv")
                pl.DataFrame(ratio_rows).write_csv(args.output / "paired-cells-paper-gfp-ratio.csv")
                manifest["paper_display"] = {"rules": args.paper_display, "gamma": args.gamma,
                                             "percell_floor_factor": args.percell_floor_factor,
                                             "percell_window": list(vc.WINDOW_PERCENTILES)}
        pl.DataFrame(reps).write_csv(args.output / "all-labelled.csv")
        manifest["all_labelled"] = {"n_alleles": ordered.height, "n_positive": n_pos, "pages": len(pages),
                                    "rows_per_page": args.rows_per_page, "order": "label desc, gene, allele",
                                    "representative_batch": "most T4 test cells (ref+var); ties: first batch by name"}

    # ── 5. Blinded set ───────────────────────────────────────────────────────
    if args.blind_panels is not None:
        rng = np.random.default_rng(vc.derived_seed(args.seed, "blinded"))
        neg_hits = labelled.filter((pl.col("label") == 0) & pl.col("hit")).sort("allele")
        neg_non = labelled.filter((pl.col("label") == 0) & ~pl.col("hit")).sort("allele")
        tps = labelled.filter(pl.col("confusion") == "TP").sort("allele")

        def draw(frame, n):
            idx = rng.choice(frame.height, size=min(n, frame.height), replace=False)
            return frame[np.sort(idx).tolist()]

        pool = pl.concat([draw(neg_hits, args.blind_hits).with_columns(role=pl.lit("label0_hit")),
                          draw(neg_non, args.blind_nonhits).with_columns(role=pl.lit("label0_nonhit_decoy")),
                          tps.with_columns(role=pl.lit("TP_decoy"))])
        pool = pool[rng.permutation(pool.height).tolist()]
        args.blind_panels.mkdir(parents=True)
        args.blind_key.parent.mkdir(parents=True, exist_ok=True)
        key, sheet = [], []
        for i, s in enumerate(pool.iter_rows(named=True), start=1):
            item = f"item{i:02d}"
            ref_left = bool(rng.integers(2))
            built = allele_rows(s["allele"], s["gene"])
            frows = [{"left": b["ref" if ref_left else "var"]["crops"], "right": b["var" if ref_left else "ref"]["crops"],
                      "windows": b["windows"], "label": f"row {j}"} for j, b in enumerate(built, start=1)]
            for mode in ("gfp", "composite"):
                fig = vc.paired_panel_figure(frows, mode, label_width=0.6, left_title="A", right_title="B",
                                             title=f"{item}  ({'GFP' if mode == 'gfp' else 'DNA blue, GFP green, AGP magenta'})")
                fig.savefig(args.blind_panels / f"{item}-{mode}.png", dpi=args.dpi)
                plt.close(fig)
            key.append({"item": item, "allele": s["allele"], "gene": s["gene"], "role": s["role"],
                        "label": s["label"], "hit": s["hit"], "reference_side": "A" if ref_left else "B",
                        "batches": ";".join(b["batch"] for b in built),
                        "batches_hit": sum(b["batch_hit"] for b in built),
                        "classifier_ids": ";".join(b["classifier_id"] for b in built)})
            sheet.append({"item": item, "rater": "", "different_yes_no_unsure": "", "compartment_A": "",
                          "compartment_B": "", "confidence_1to3": "", "notes": ""})
        pl.DataFrame(key).write_csv(args.blind_key)
        pl.DataFrame(sheet).write_csv(args.blind_panels / "rating-sheet.csv")
        (args.blind_panels / "README.txt").write_text(
            f"Blinded paired single-cell panels (issue #20), {pool.height} items.\n\n"
            "Each item shows two groups of the same protein in the same plate: columns A and B, one row per\n"
            "experimental batch, 6 random cells per group per row. One side is the reference protein and the\n"
            "other a missense variant; which side is which is randomised per item. Both sides of an item share\n"
            "one intensity window per channel. Files: <item>-gfp.png (GFP grayscale) and <item>-composite.png\n"
            "(DNA blue, GFP green, AGP magenta).\n\n"
            "For each item fill in rating-sheet.csv (one copy per rater):\n"
            "  different_yes_no_unsure: does the GFP localization of A differ from B?\n"
            "  compartment_A / compartment_B: the main compartment(s) of GFP on each side\n"
            "    (e.g. nucleus, cytoplasm, plasma membrane, ER, Golgi, mitochondria, vesicles, aggregates)\n"
            "  confidence_1to3: 1 low, 3 high.\n"
            "Please rate independently and do not consult the analysis outputs while rating.\n")
        manifest["blinded"] = {"n_items": pool.height, "panels": str(args.blind_panels.resolve()),
                               "key": str(args.blind_key.resolve()), "requested_hits": args.blind_hits,
                               "available_label0_hits": neg_hits.height, "nonhit_decoys": args.blind_nonhits,
                               "tp_decoys": tps.height}
    save_json(args.output / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ["confusion_counts", "selected"]}, indent=1))


if __name__ == "__main__":
    main()
