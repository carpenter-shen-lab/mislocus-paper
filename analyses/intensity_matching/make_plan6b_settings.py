#!/usr/bin/env python3
"""Write the plan 6b matched-scoring settings (issue #4).

Each output is ``configs/analysis/settings.json`` unchanged plus an
``intensity_matching`` block: the pinned matching config, the mode, and the
per-batch intensity tables (paths relative to the scoring data root, sha256).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--modes", nargs="+", default=["gfp", "4ch"])
    ap.add_argument("--output-dir", type=Path, default=ROOT / "configs/rebuttal_b")
    ap.add_argument("--config", default="configs/rebuttal_b/intensity-matching.json")
    a = ap.parse_args()
    base = json.loads((ROOT / "configs/analysis/settings.json").read_text())
    config = a.config
    tables = {b: {"path": f"intensity/{b}/intensity.parquet", "sha256": sha256(a.data_root / f"intensity/{b}/intensity.parquet")}
              for b in base["batches"]}
    for mode in a.modes:
        settings = {**base, "intensity_matching": {"config": config, "config_sha256": sha256(ROOT / config),
                                                   "mode": mode, "tables": tables}}
        path = a.output_dir / f"settings-plan6b-{mode}.json"
        path.write_text(json.dumps(settings, indent=2) + "\n")
        print(path, sha256(path))


if __name__ == "__main__":
    main()
