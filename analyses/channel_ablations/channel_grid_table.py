#!/usr/bin/env python3
"""Frozen SubCell channel grid table (issue #4 plan 3), from completed outputs only (read-only).

Inputs: the summary.json written by summarize_tables.py for one combined report (all settings share
support), and one completed HPA evaluator directory per representation (--hpa MODEL DIR).
Per setting: XGB median allele AUROC, hit fractions (three cohorts), control fraction above threshold;
PA median normalized mAP, hit fractions, control fraction above threshold; HPA locations displayed
(>= 3 measured genes), their mean display score and how many have BH q < 0.05 (pre-display family).
Rankings: each metric is ranked across settings (1 = best) so rank changes between channel configs
can be read off directly. Writes grid.csv, grid.json and grid.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

LABELS = {
    "subcell_frozen_bg_vit": "SubCell ViT frozen 2ch (DNA,GFP)", "subcell_frozen_bg_mae": "SubCell MAE frozen 2ch (DNA,GFP)",
    "subcell_frozen_rbg_vit": "SubCell ViT frozen 3ch (AGP,DNA,GFP)", "subcell_frozen_rbg_mae": "SubCell MAE frozen 3ch (AGP,DNA,GFP)",
    "subcell_frozen_rybg_vit": "SubCell ViT frozen 4ch", "subcell_frozen_rybg_mae": "SubCell MAE frozen 4ch",
    "subcell_finetuned_vit": "SubCell ViT fine-tuned 4ch", "subcell_finetuned_mae": "SubCell MAE fine-tuned 4ch",
    "subcell_portable_rbg_vit": "SubCell ViT frozen 3ch, released (April extractor)",
    "subcell_portable_rbg_mae": "SubCell MAE frozen 3ch, released (April extractor)",
    "cellprofiler": "CellProfiler", "vit": "MorphEm",
}
COHORTS = ["any_available", "complete_pair_any", "complete_pair_all"]


def hpa_summary(directory: Path, channel: str) -> dict:
    table = pl.read_csv(directory / "display.csv").filter(pl.col("channel") == channel)
    return {"hpa_locations": table.height, "hpa_mean_display": float(table["display_mAP_hpa_norm"].mean()),
            "hpa_significant": int(table["below_corrected_p_hpa"].sum())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--hpa", nargs=2, action="append", default=[], metavar=("MODEL", "DIR"))
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    summary = json.loads(a.summary.read_text())["summary"]
    hpa = {m: Path(d) for m, d in a.hpa}
    rows = {}
    for r in summary:
        key = (r["representation"], r["channel"])
        row = rows.setdefault(key, {"representation": r["representation"], "channel": r["channel"],
                                    "label": f'{LABELS.get(r["representation"], r["representation"])} {r["channel"]}'})
        rule = "allret" if r["all_rule"] == "all_retained_batches" else "anypair"
        t = r["task"]
        if rule == "allret":
            row[f"{t}_median_score"] = r["median_experimental_score"]
            row[f"{t}_control_above"] = r["control_frac_above_threshold"]
            row[f"{t}_hit_any_available"] = r.get("hit_any_available")
            row[f"{t}_hit_complete_pair_any"] = r.get("hit_complete_pair_any")
        row[f"{t}_hit_complete_pair_all_{rule}"] = r.get("hit_complete_pair_all")
    for (model, channel), row in rows.items():
        if model in hpa:
            row.update(hpa_summary(hpa[model], channel))
    frame = pl.DataFrame(list(rows.values()))
    higher_better = [c for c in frame.columns if c.startswith(("xgb_median", "pa_median", "xgb_hit", "pa_hit", "hpa_mean", "hpa_sig"))]
    for c in higher_better:
        frame = frame.with_columns(pl.col(c).rank("min", descending=True).cast(pl.Int64).alias(f"rank_{c}"))
    a.output.mkdir(parents=True, exist_ok=True)
    frame.write_csv(a.output / "grid.csv")
    (a.output / "grid.json").write_text(json.dumps(frame.to_dicts(), indent=1) + "\n")
    shown = ["label", "xgb_median_score", "xgb_hit_complete_pair_any", "xgb_hit_complete_pair_all_allret",
             "xgb_hit_complete_pair_all_anypair", "xgb_control_above", "pa_median_score", "pa_hit_complete_pair_any",
             "pa_hit_complete_pair_all_allret", "pa_hit_complete_pair_all_anypair", "pa_control_above",
             "hpa_mean_display", "hpa_significant", "hpa_locations"]
    shown = [c for c in shown if c in frame.columns]
    lines = ["| " + " | ".join(shown) + " |", "|" + "---|" * len(shown)]
    for r in frame.iter_rows(named=True):
        cells = []
        for c in shown:
            v = r[c]
            rank = r.get(f"rank_{c}")
            cells.append(v if isinstance(v, str) else ("" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
                                                       + (f" ({rank})" if rank is not None else "")))
        lines.append("| " + " | ".join(cells) + " |")
    (a.output / "grid.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
