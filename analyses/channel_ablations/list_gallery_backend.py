#!/usr/bin/env python3
"""List the public cellpainting-gallery backend objects for the MisLocus batches (issue #4, plan 6b).

Anonymous HTTPS ListObjectsV2 only; downloads nothing. Writes a JSON listing with
per-object key/size/ETag and per-batch totals (SQLite vs other files).
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BUCKET = "https://cellpainting-gallery.s3.amazonaws.com/"
PREFIX = "cpg0020-varchamp/broad/workspace/backend/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
BATCHES = ["2024_01_23_Batch_7", "2024_02_06_Batch_8", "2025_01_27_Batch_13",
           "2025_01_28_Batch_14", "2025_03_17_Batch_15", "2025_03_17_Batch_16"]


def list_objects(prefix: str) -> list[dict]:
    out, token = [], None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token:
            query["continuation-token"] = token
        req = urllib.request.Request(BUCKET + "?" + urllib.parse.urlencode(query),
                                     headers={"User-Agent": "generic-client"})
        with urllib.request.urlopen(req, timeout=60) as r:
            root = ET.fromstring(r.read())
        for c in root.findall("s3:Contents", NS):
            out.append({"key": c.find("s3:Key", NS).text, "size": int(c.find("s3:Size", NS).text),
                        "etag": c.find("s3:ETag", NS).text.strip('"'),
                        "last_modified": c.find("s3:LastModified", NS).text})
        if root.find("s3:IsTruncated", NS).text != "true":
            return out
        token = root.find("s3:NextContinuationToken", NS).text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    listing = {"bucket": BUCKET, "prefix": PREFIX, "batches": {}}
    for batch in BATCHES:
        objs = list_objects(PREFIX + batch + "/")
        sqlite = [o for o in objs if o["key"].endswith(".sqlite")]
        listing["batches"][batch] = {
            "objects": objs,
            "n_objects": len(objs),
            "n_sqlite": len(sqlite),
            "sqlite_bytes": sum(o["size"] for o in sqlite),
            "all_bytes": sum(o["size"] for o in objs),
            "plates": sorted({o["key"].split("/")[-2] for o in sqlite}),
        }
        b = listing["batches"][batch]
        print(f"{batch}: {b['n_sqlite']} sqlite, {b['sqlite_bytes']/1e9:.1f} GB; "
              f"{b['n_objects']} objects, {b['all_bytes']/1e9:.1f} GB total")
    listing["total_sqlite_bytes"] = sum(b["sqlite_bytes"] for b in listing["batches"].values())
    listing["total_all_bytes"] = sum(b["all_bytes"] for b in listing["batches"].values())
    print(f"TOTAL sqlite {listing['total_sqlite_bytes']/1e9:.1f} GB; all {listing['total_all_bytes']/1e9:.1f} GB")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(listing, indent=1) + "\n")


if __name__ == "__main__":
    main()
