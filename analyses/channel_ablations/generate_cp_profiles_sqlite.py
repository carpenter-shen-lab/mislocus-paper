#!/usr/bin/env python3
"""Merge CellProfiler SQLite backends into per-batch profiles (issue #4, plan 6b).

Port of the original pipeline's ``02_generate_profiles.py --source sqlite``
(old repository ``2026_03_03_prot_loc_rep_benchmark``) without its ``aws``
download step and with explicit paths. The SQL is unchanged:

* Cytoplasm is the anchor; Image supplies Plate/Well/Site, Cells and Nuclei
  join through ``Cytoplasm_Parent_Cells`` / ``Cytoplasm_Parent_Nuclei``
  within the same TableNumber/ImageNumber;
* the platemap (``Metadata_`` prefixed, ``plate`` dropped) is inner-joined
  on the well;
* plates are concatenated with ``union_by_name`` and every Brightfield column
  is dropped.

Differences from the original, none of which changes values: SQLite files
are ATTACHed ``READ_ONLY`` (the original used ``sqlite_scan``; both use the
same DuckDB sqlite scanner and type mapping), the DuckDB extension directory
is explicit, and no network download of data is performed.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import duckdb


def load_barcode_platemap(metadata_dir: Path) -> dict[str, str]:
    with open(metadata_dir / "barcode_platemap.csv") as fh:
        return {row["Assay_Plate_Barcode"]: row["Plate_Map_Name"] for row in csv.DictReader(fh)}


def register_platemap(conn, metadata_dir: Path, plate: str, barcode_map: dict[str, str]) -> bool:
    name = barcode_map.get(plate)
    if name is None:
        print(f"WARNING no platemap mapping for {plate}", flush=True)
        return False
    path = metadata_dir / "platemap" / f"{name}.txt"
    if not path.exists():
        print(f"WARNING platemap file missing {path}", flush=True)
        return False
    conn.execute(f"""CREATE OR REPLACE TABLE platemap AS SELECT * FROM read_csv_auto(
        '{path}', delim='\t', hive_partitioning=false)""")
    cols = [d[0] for d in conn.execute("SELECT * FROM platemap LIMIT 0").description]
    rename = ", ".join(f'"{c}" AS "Metadata_{c}"' for c in cols if c != "plate")
    conn.execute(f"CREATE OR REPLACE TABLE platemap AS SELECT {rename} FROM platemap")
    return True


def process_plate(conn, sqlite_path: Path, plate: str, metadata_dir: Path,
                  barcode_map: dict[str, str], out: Path) -> int:
    conn.execute(f"ATTACH '{sqlite_path}' AS src (TYPE sqlite, READ_ONLY)")
    try:
        conn.execute("""
            CREATE OR REPLACE TABLE merged AS
            WITH image_meta AS (
                SELECT TableNumber, ImageNumber, Metadata_Plate, Metadata_Well, Metadata_Site
                FROM src.Image
            )
            SELECT
                im.Metadata_Plate,
                im.Metadata_Well,
                im.Metadata_Site,
                cy.TableNumber AS Metadata_TableNumber,
                cy.ImageNumber AS Metadata_ImageNumber,
                cy.ObjectNumber AS Metadata_ObjectNumber,
                cy.Cytoplasm_Parent_Cells AS Metadata_Cytoplasm_Parent_Cells,
                cy.Cytoplasm_Parent_Nuclei AS Metadata_Cytoplasm_Parent_Nuclei,
                c.* EXCLUDE (TableNumber, ImageNumber, ObjectNumber),
                cy.* EXCLUDE (TableNumber, ImageNumber, ObjectNumber,
                              Cytoplasm_Parent_Cells, Cytoplasm_Parent_Nuclei),
                n.* EXCLUDE (TableNumber, ImageNumber, ObjectNumber)
            FROM src.Cytoplasm cy
            JOIN image_meta im
                ON cy.TableNumber = im.TableNumber AND cy.ImageNumber = im.ImageNumber
            JOIN src.Cells c
                ON cy.TableNumber = c.TableNumber AND cy.ImageNumber = c.ImageNumber
                AND cy.Cytoplasm_Parent_Cells = c.ObjectNumber
            JOIN src.Nuclei n
                ON cy.TableNumber = n.TableNumber AND cy.ImageNumber = n.ImageNumber
                AND cy.Cytoplasm_Parent_Nuclei = n.ObjectNumber
        """)
    finally:
        conn.execute("DETACH src")
    if register_platemap(conn, metadata_dir, plate, barcode_map):
        conn.execute("""CREATE OR REPLACE TABLE merged AS SELECT m.*, p.* FROM merged m
                        INNER JOIN platemap p ON m.Metadata_Well = p.Metadata_well_position""")
        conn.execute("DROP TABLE IF EXISTS platemap")
    rows = conn.execute("SELECT COUNT(*) FROM merged").fetchone()[0]
    if rows:
        conn.execute(f"COPY merged TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)")
    conn.execute("DROP TABLE IF EXISTS merged")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", required=True)
    ap.add_argument("--sqlite-root", type=Path, required=True, help="<root>/<batch>/<plate>/<plate>.sqlite")
    ap.add_argument("--metadata-root", type=Path, required=True, help="<root>/<batch>/{barcode_platemap.csv,platemap/}")
    ap.add_argument("--output-dir", type=Path, required=True, help="writes <output-dir>/<batch>/profiles.parquet")
    ap.add_argument("--extension-dir", type=Path, required=True)
    ap.add_argument("--temp-dir", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--memory-limit", default="64GB")
    a = ap.parse_args()
    batch_dir = a.sqlite_root / a.batch
    plates = sorted(d.name for d in batch_dir.iterdir() if d.is_dir() and (d / f"{d.name}.sqlite").exists())
    metadata_dir = a.metadata_root / a.batch
    barcode_map = load_barcode_platemap(metadata_dir)
    out_dir = a.output_dir / a.batch
    out_dir.mkdir(parents=True, exist_ok=True)
    a.temp_dir.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(":memory:", config={"extension_directory": str(a.extension_dir)})
    conn.execute(f"SET memory_limit = '{a.memory_limit}'")
    conn.execute(f"SET threads = {a.threads}")
    conn.execute(f"SET temp_directory = '{a.temp_dir}'")
    conn.execute("SET preserve_insertion_order = false")
    conn.execute("SET enable_progress_bar = false")
    conn.execute("LOAD sqlite")
    receipt = {"batch": a.batch, "plates": {}, "duckdb": duckdb.__version__}
    parts = []
    for i, plate in enumerate(plates):
        t0 = time.time()
        out = out_dir / f"{plate}.parquet"
        rows = process_plate(conn, batch_dir / plate / f"{plate}.sqlite", plate, metadata_dir, barcode_map, out)
        receipt["plates"][plate] = {"rows": rows, "seconds": round(time.time() - t0, 1),
                                    "platemap": barcode_map.get(plate)}
        print(f"[{i + 1}/{len(plates)}] {plate}: {rows} rows {time.time() - t0:.0f}s", flush=True)
        if rows:
            parts.append(out)
    parts = [p for p in parts if "_widefield" not in p.name]
    final = out_dir / "profiles.parquet"
    sql = ", ".join(f"'{p}'" for p in parts)
    conn.execute(f"""COPY (SELECT COLUMNS(c -> c NOT LIKE '%Brightfield%')
                          FROM read_parquet([{sql}], union_by_name=true))
                     TO '{final}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 100000)""")
    receipt["rows"] = conn.execute(f"SELECT COUNT(*) FROM read_parquet('{final}')").fetchone()[0]
    conn.close()
    for p in parts:
        p.unlink()
    (out_dir / "profiles-receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps({"batch": a.batch, "rows": receipt["rows"]}), flush=True)


if __name__ == "__main__":
    main()
