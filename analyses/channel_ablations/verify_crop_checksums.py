#!/usr/bin/env python3
"""Rehash every unpacked crop file against the extractor's ``extraction.json``.

Read-only. Writes one JSON receipt (and a per-file CSV of mismatches) to an
owned output directory. Intended for issue #4 step 0.

    python -I analyses/channel_ablations/verify_crop_checksums.py \
        --crops $MISLOCUS_CROPS --output RUN/step0/crop-checksums.json --workers 4
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def sha256_file(path: Path, chunk: int = 16 << 20) -> tuple[str, int]:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def check_one(root: Path, rel: str, expected: dict) -> dict:
    p = root / rel
    if not p.exists():
        return {"path": rel, "status": "missing"}
    digest, size = sha256_file(p)
    ok = digest == expected["sha256"] and size == expected["size"]
    return {
        "path": rel,
        "status": "ok" if ok else "mismatch",
        "sha256": digest,
        "size": size,
        "expected_sha256": expected["sha256"],
        "expected_size": expected["size"],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    manifest_path = args.crops / "extraction.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    files: dict = manifest["files"]

    # Files present on disk but absent from the manifest (excluding manifest/source files).
    on_disk = set()
    for batch_dir in sorted(p for p in args.crops.iterdir() if p.is_dir()):
        for dirpath, _dirs, names in os.walk(batch_dir):
            for n in names:
                on_disk.add(str(Path(dirpath, n).relative_to(args.crops)))
    unlisted = sorted(on_disk - set(files))

    t0 = time.time()
    results = []
    done_bytes = 0
    total_bytes = sum(v["size"] for v in files.values())
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(check_one, args.crops, rel, exp) for rel, exp in sorted(files.items())]
        for i, fut in enumerate(cf.as_completed(futs), 1):
            r = fut.result()
            results.append(r)
            done_bytes += r.get("size", 0)
            if i % 500 == 0:
                rate = done_bytes / max(time.time() - t0, 1e-9) / 1e9
                print(f"{i}/{len(futs)} files, {done_bytes/1e9:.1f}/{total_bytes/1e9:.1f} GB, {rate:.2f} GB/s",
                      flush=True)

    bad = [r for r in results if r["status"] != "ok"]
    receipt = {
        "crops_root": str(args.crops),
        "extraction_json": str(manifest_path),
        "extraction_json_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "source_archive_sha256": manifest.get("source_archive_sha256"),
        "files_listed": len(files),
        "files_checked": len(results),
        "bytes_checked": done_bytes,
        "bytes_expected": total_bytes,
        "ok": sum(r["status"] == "ok" for r in results),
        "mismatch": sum(r["status"] == "mismatch" for r in results),
        "missing": sum(r["status"] == "missing" for r in results),
        "unlisted_on_disk": unlisted,
        "problems": bad,
        "passed": not bad and not unlisted,
        "seconds": round(time.time() - t0, 1),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=1) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("problems", "unlisted_on_disk")}, indent=1))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
