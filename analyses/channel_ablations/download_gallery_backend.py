#!/usr/bin/env python3
"""Download and verify the public cpg0020 backend files (issue #4, plan 6b).

Anonymous HTTPS GET of the objects in a listing written by
``list_gallery_backend.py``. Downloads are resumable (HTTP Range on a
``.part`` file), run at most ``--workers`` (<= 4) at a time, and are rate
limited per worker. Every finished file is verified against the listing:

* size must equal the listed size;
* the S3 ETag is recomputed: a plain MD5 for single-part uploads, or for
  multipart ETags (``<md5>-<n>``) the MD5 of concatenated per-part MD5s for
  every MiB-aligned part size consistent with ``n`` parts (the receipt
  records which part size reproduced the ETag);
* sha256 is recorded.

Only files that pass are renamed to their final name. Downloaded files are
treated as data only; nothing from them is executed. Receipts are appended to
``<dest>/receipts.jsonl``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "https://cellpainting-gallery.s3.amazonaws.com/"
PREFIX = "cpg0020-varchamp/broad/workspace/backend/"
CHUNK = 1 << 20
MIB = 1 << 20
_lock = threading.Lock()


def candidate_part_sizes(size: int, n_parts: int) -> list[int]:
    """MiB-aligned part sizes P with ceil(size / P) == n_parts."""
    if n_parts <= 1:
        return []
    lo = math.ceil(size / n_parts)
    hi = math.ceil(size / (n_parts - 1)) - 1 if n_parts > 1 else size
    out = []
    for mib in range(max(1, lo // MIB), hi // MIB + 2):
        p = mib * MIB
        if lo <= p <= hi and math.ceil(size / p) == n_parts:
            out.append(p)
    return out


def verify_file(path: Path, size: int, etag: str) -> dict:
    """Recompute sha256 and the S3 ETag of a local file."""
    actual = path.stat().st_size
    rec = {"size_ok": actual == size, "actual_size": actual}
    sha = hashlib.sha256()
    if "-" in etag:
        md5_hex, n = etag.split("-")
        n_parts = int(n)
        cands = candidate_part_sizes(size, n_parts)
        state = {p: {"p": p, "cur": hashlib.md5(), "left": p, "digests": []} for p in cands}
        whole = None
    else:
        md5_hex, n_parts, cands, state = etag, 1, [], {}
        whole = hashlib.md5()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(8 * MIB)
            if not buf:
                break
            sha.update(buf)
            if whole is not None:
                whole.update(buf)
            for st in state.values():
                view = memoryview(buf)
                while len(view):
                    take = min(st["left"], len(view))
                    st["cur"].update(view[:take])
                    st["left"] -= take
                    view = view[take:]
                    if st["left"] == 0:
                        st["digests"].append(st["cur"].digest())
                        st["cur"] = hashlib.md5()
                        st["left"] = st["p"]
    rec["sha256"] = sha.hexdigest()
    if whole is not None:
        rec["etag_computed"] = whole.hexdigest()
        rec["etag_ok"] = rec["etag_computed"] == md5_hex
        rec["etag_form"] = "single-part md5"
    else:
        matched = None
        for p, st in state.items():
            digests = list(st["digests"])
            if st["left"] != p:  # trailing partial part
                digests.append(st["cur"].digest())
            if len(digests) != n_parts:
                continue
            comp = hashlib.md5(b"".join(digests)).hexdigest()
            if comp == md5_hex:
                matched = p
                break
        rec["etag_form"] = f"multipart n={n_parts}"
        rec["etag_part_size_candidates"] = cands
        rec["etag_part_size"] = matched
        rec["etag_ok"] = matched is not None
    rec["ok"] = bool(rec["size_ok"] and rec["etag_ok"])
    return rec


def download(obj: dict, dest: Path, rate: float, retries: int) -> dict:
    rel = obj["key"][len(PREFIX):]
    final = dest / rel
    part = final.with_name(final.name + ".part")
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists() and final.stat().st_size == obj["size"]:
        return {"key": obj["key"], "status": "present", "path": str(final)}
    url = BUCKET + obj["key"]
    t0 = time.time()
    for attempt in range(retries):
        have = part.stat().st_size if part.exists() else 0
        if have > obj["size"]:
            part.unlink()
            have = 0
        if have == obj["size"]:
            break
        req = urllib.request.Request(url, headers={"User-Agent": "generic-client",
                                                   "Range": f"bytes={have}-"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(part, "ab") as fh:
                if have and r.status != 206:
                    raise RuntimeError(f"server ignored Range (status {r.status})")
                start, sent = time.time(), 0
                while True:
                    buf = r.read(CHUNK)
                    if not buf:
                        break
                    fh.write(buf)
                    sent += len(buf)
                    if rate > 0:
                        ahead = sent / rate - (time.time() - start)
                        if ahead > 0:
                            time.sleep(ahead)
        except Exception as exc:  # noqa: BLE001 - network errors are retried
            print(f"retry {attempt + 1}/{retries} {rel}: {exc}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    rec = {"key": obj["key"], "listed_size": obj["size"], "listed_etag": obj["etag"],
           "last_modified": obj["last_modified"], "path": str(final),
           "download_seconds": round(time.time() - t0, 1)}
    if not part.exists():
        rec.update(status="failed", ok=False)
        return rec
    rec.update(verify_file(part, obj["size"], obj["etag"]))
    if rec["ok"]:
        os.replace(part, final)
        rec["status"] = "verified"
    else:
        bad = part.with_name(part.name + ".bad")
        os.replace(part, bad)
        rec["status"] = "verification_failed"
        rec["path"] = str(bad)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--listing", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rate-mb", type=float, default=50.0, help="per-worker MB/s cap (0 = none)")
    ap.add_argument("--retries", type=int, default=20)
    ap.add_argument("--batches", nargs="*")
    ap.add_argument("--suffixes", nargs="*", default=[".sqlite", ".csv"])
    ap.add_argument("--verify-only", action="store_true",
                    help="re-verify already present final files (writes verify receipts)")
    a = ap.parse_args()
    if a.workers > 4:
        raise SystemExit("at most 4 concurrent downloads")
    listing = json.loads(a.listing.read_text())
    objs = [o for b, v in listing["batches"].items() if not a.batches or b in a.batches
            for o in v["objects"] if o["key"].endswith(tuple(a.suffixes))]
    objs.sort(key=lambda o: o["size"])
    a.dest.mkdir(parents=True, exist_ok=True)
    receipts = a.dest / ("verify-receipts.jsonl" if a.verify_only else "receipts.jsonl")
    print(f"{len(objs)} objects, {sum(o['size'] for o in objs) / 1e9:.1f} GB", flush=True)
    failures = 0

    def work(o):
        if a.verify_only:
            p = a.dest / o["key"][len(PREFIX):]
            rec = {"key": o["key"], "path": str(p), "listed_size": o["size"], "listed_etag": o["etag"]}
            if not p.exists():
                rec.update(status="missing", ok=False)
            else:
                rec.update(verify_file(p, o["size"], o["etag"]))
                rec["status"] = "verified" if rec["ok"] else "verification_failed"
            return rec
        return download(o, a.dest, a.rate_mb * 1e6, a.retries)

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(work, o): o for o in objs}
        for f in as_completed(futs):
            rec = f.result()
            rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            with _lock, open(receipts, "a") as fh:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
            if rec["status"] not in ("verified", "present"):
                failures += 1
            print(f"{rec['status']}: {rec['key']}", flush=True)
    print(f"done; failures={failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
