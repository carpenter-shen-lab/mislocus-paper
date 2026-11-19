#!/usr/bin/env python3
"""Build Lacoste 2024 localization labels (L0 author, L1 text rule, optional L2 legacy) for MisLocus alleles.

Sources are fetched by URL (or read from --source-dir) and verified by the sha256
pinned in the config. Table S1 is copyrighted: keep it outside the repository.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

import pandas as pd

from prot_loc_benchmark.benchmark.localization_labels import (Vocabulary, agreement, author_calls, build_labels,
                                                              text_major_change_labels)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name: str, spec: dict, source_dir: Path) -> Path:
    path = source_dir / Path(spec["url"]).name
    if not path.exists():
        source_dir.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "prot-loc-benchmark"})
        with urllib.request.urlopen(req, timeout=120) as r, path.open("xb") as f:
            f.write(r.read())
    digest = sha256(path)
    if digest != spec["sha256"]:
        raise ValueError(f"{name}: sha256 {digest} != pinned {spec['sha256']} ({path})")
    return path


def read_alleles(paths: list[Path]) -> list[str]:
    alleles = set()
    for p in paths:
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        col = "allele" if "allele" in df.columns else "Metadata_gene_allele"
        alleles |= set(df[col].dropna().astype(str))
    return sorted(alleles)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=Path("configs/analysis/localization_labels.json"))
    ap.add_argument("--source-dir", type=Path, required=True, help="Download cache for the pinned sources (outside the repo)")
    ap.add_argument("--alleles", type=Path, nargs="+", required=True,
                    help="Tables with an 'allele' or 'Metadata_gene_allele' column (e.g. hit-cohort allele_summary.parquet)")
    ap.add_argument("--legacy-labels", type=Path, help="Optional April 2026 00e CSV (sha256 pinned in config)")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = json.loads(args.config.read_text())
    src = {k: fetch(k, v, args.source_dir) for k, v in cfg["sources"].items()}

    authors = author_calls(src["table_s1"], cfg["sources"]["table_s1"]["sheet"])
    vocab = Vocabulary(cfg["vocabulary"])
    l1_all = text_major_change_labels(pd.read_csv(src["set1_set2"]), vocab, cfg["l1_rule"]["jaccard_threshold"])
    offsets = {o["gene"]: o["lacoste_minus_mislocus"] for o in cfg["matching"]["isoform_offsets"]}

    legacy = None
    if args.legacy_labels:
        if sha256(args.legacy_labels) != cfg["legacy"]["sha256"]:
            raise ValueError("Legacy label CSV does not match the pinned sha256")
        lg = pd.read_csv(args.legacy_labels)
        lg = lg[lg[cfg["legacy"]["column"]].notna()]
        legacy = pd.DataFrame({"allele": lg.Metadata_gene_allele,
                               "legacy_call": lg[cfg["legacy"]["column"]].map({True: 1.0, False: 0.0, "True": 1.0, "False": 0.0})})
        legacy = legacy.drop_duplicates("allele")

    alleles = read_alleles(args.alleles)
    labels = build_labels(alleles, authors, l1_all, offsets, legacy)

    # L1 validity: agreement with the authors' calls over every Lacoste variant.
    both = l1_all.merge(authors, on="lacoste_variant", how="inner")
    l1_vs_l0 = agreement(both.author_call, both.l1_call)

    args.output.mkdir(parents=True)
    labels.to_csv(args.output / "localization_labels.csv", index=False)
    l1_all.merge(authors, on="lacoste_variant", how="outer").to_csv(args.output / "lacoste_all_variants_L0_L1.csv", index=False)
    tiers = [c for c in ["L0_author", "L1_text_major_change", "L0L1_combined", "L2_legacy"] if c in labels]
    counts = {t: {"labeled": int(labels[t].notna().sum()), "positive": int((labels[t] == 1).sum()),
                  "negative": int((labels[t] == 0).sum()), "genes": int(labels.loc[labels[t].notna(), "gene"].nunique()),
                  "positive_genes": int(labels.loc[labels[t] == 1, "gene"].nunique())} for t in tiers}
    receipt = {"config_sha256": sha256(args.config), "sources_sha256": {k: sha256(p) for k, p in src.items()},
               "allele_inputs": {str(p): sha256(p) for p in args.alleles}, "n_input_alleles": len(alleles),
               "matched_alleles": len(labels), "match_types": labels.match_type.value_counts().to_dict() if len(labels) else {},
               "tier_counts": counts, "L1_vs_L0_all_lacoste": l1_vs_l0,
               "outputs_sha256": {n: sha256(args.output / n) for n in ["localization_labels.csv", "lacoste_all_variants_L0_L1.csv"]}}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=1, default=str))
    print(json.dumps({k: receipt[k] for k in ["matched_alleles", "match_types", "tier_counts", "L1_vs_L0_all_lacoste"]}, indent=1, default=str))


if __name__ == "__main__":
    main()
