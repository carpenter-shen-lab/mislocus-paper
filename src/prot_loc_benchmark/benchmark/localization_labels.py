"""External localization labels for MisLocus variants (Lacoste et al. 2024).

Two label tiers are built from the authors' public files:

* L0 (primary): the authors' own two-round mislocalization call from Table S1.
* L1 (secondary): a same-plate "major change" rule over the per-well free-text
  annotations in the Cell Painting Gallery ``set1_set2.csv`` file.

All rules are parameterised by ``configs/analysis/localization_labels.json`` so
they are fixed before any score is joined.
"""
from __future__ import annotations

import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

AA3 = {"Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
       "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
       "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V", "Ter": "*", "Sec": "U"}
_ALLELE = re.compile(r"^(?P<gene>[^_]+)_(?P<ref>[A-Z][a-z]{2})(?P<pos>\d+)(?P<alt>[A-Z][a-z]{2})$")
LOC_COLUMNS = ["Loc 1", "Loc 2", "Loc 3", "Loc 4", "Loc 5", "Loc 6", "Loc 7", "Metadata_Location"]


# ---------------------------------------------------------------------------
# Allele matching
# ---------------------------------------------------------------------------
def lacoste_keys(allele: str, offsets: dict[str, int] | None = None) -> list[tuple[str, str]]:
    """Return ``[(lacoste_variant, match_type), ...]`` for a MisLocus allele.

    ``SYMBOL_Aaa123Bbb`` becomes ``"SYMBOL A123B"`` (match_type ``exact``). A
    documented isoform offset adds ``"SYMBOL A{123+offset}B"`` (``isoform_offset``).
    Unparseable alleles (WT, controls, typos) return an empty list.
    """
    m = _ALLELE.match(allele)
    if not m or m["ref"] not in AA3 or m["alt"] not in AA3:
        return []
    gene, pos = m["gene"], int(m["pos"])
    ref, alt = AA3[m["ref"]], AA3[m["alt"]]
    keys = [(f"{gene} {ref}{pos}{alt}", "exact")]
    if offsets and gene in offsets:
        keys.append((f"{gene} {ref}{pos + offsets[gene]}{alt}", "isoform_offset"))
    return keys


# ---------------------------------------------------------------------------
# Minimal xlsx reader (stdlib only; avoids an openpyxl dependency)
# ---------------------------------------------------------------------------
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
       "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def _col_index(ref: str) -> int:
    letters = re.match(r"[A-Z]+", ref).group(0)
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx_sheet(path: str | Path, sheet: str) -> pd.DataFrame:
    """Read one worksheet (first row = header) as strings/None."""
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels.iter(_REL + "Relationship")}
        rid = next((s.get("{%s}id" % _NS["r"]) for s in wb.iter("{%s}sheet" % _NS["m"]) if s.get("name") == sheet), None)
        if rid is None:
            raise KeyError(f"Sheet not found: {sheet}")
        target = targets[rid].lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter("{%s}si" % _NS["m"]):
                shared.append("".join(t.text or "" for t in si.iter("{%s}t" % _NS["m"])))
        rows = []
        for row in ET.fromstring(z.read(target)).iter("{%s}row" % _NS["m"]):
            values = {}
            for c in row.iter("{%s}c" % _NS["m"]):
                t = c.get("t")
                if t == "inlineStr":
                    value = "".join(x.text or "" for x in c.iter("{%s}t" % _NS["m"]))
                else:
                    v = c.find("m:v", _NS)
                    if v is None:
                        continue
                    value = shared[int(v.text)] if t == "s" else v.text
                values[_col_index(c.get("r"))] = value
            if values:
                rows.append([values.get(i) for i in range(max(values) + 1)])
    header = [str(h).strip() if h is not None else f"col{i}" for i, h in enumerate(rows[0])]
    body = [r + [None] * (len(header) - len(r)) for r in rows[1:]]
    return pd.DataFrame([r[:len(header)] for r in body], columns=header)


def author_calls(table_s1: str | Path, sheet: str = "Variant annotation") -> pd.DataFrame:
    """Authors' per-variant call: ``lacoste_variant, author_call (1/0/NaN), author_phenotype``."""
    df = read_xlsx_sheet(table_s1, sheet)
    alt = df["Variant (alternative)"] if "Variant (alternative)" in df else pd.Series([None] * len(df))
    out = pd.DataFrame({
        "lacoste_variant": df["Variant"].astype(str).str.strip(),
        "alternative_name": alt.where(alt.notna(), None).map(lambda v: v.strip() if isinstance(v, str) else None),
        "author_call": pd.to_numeric(df["Mislocalized"], errors="coerce"),
        "author_phenotype": df["Mislocalization phenotype"],
    })
    if out.lacoste_variant.duplicated().any():
        # Keep a variant only if its duplicated rows agree.
        out = out.groupby("lacoste_variant").agg(
            alternative_name=("alternative_name", "first"),
            author_call=("author_call", lambda s: s.iloc[0] if s.nunique(dropna=False) == 1 else float("nan")),
            author_phenotype=("author_phenotype", "first")).reset_index()
    bad = out.author_call.notna() & ~out.author_call.isin([0, 1])
    if bad.any():
        raise ValueError("Unexpected Mislocalized values: " + str(out.loc[bad, "author_call"].unique()))
    return out


# ---------------------------------------------------------------------------
# L1: controlled vocabulary and same-plate major-change rule
# ---------------------------------------------------------------------------
class Vocabulary:
    def __init__(self, cfg: dict):
        self.hedge = re.compile(cfg["hedge_regex"])
        self.negation = re.compile(cfg["negation_regex"])
        self.split = re.compile(cfg["split_regex"])
        self.compartments = [(re.compile(rx), name) for rx, name in cfg["compartments"]]

    def token(self, token: str) -> tuple[set[str], set[str], bool | None]:
        """Map one free-text token to (confident, hedged, expressed_flag)."""
        t = token.strip().lower()
        if not t or t in {"x", "-", "?"} or re.fullmatch(r"[\d\s()]+", t):
            return set(), set(), None
        conf, hedged = set(), set()
        is_hedged = bool(self.hedge.search(t))
        for part in self.split.split(re.sub(r"\(.*?\)", "", t)):
            p = part.strip(" !*.")
            if not p:
                continue
            if any(name == "NOT_EXPRESSED" and rx.search(p) for rx, name in self.compartments):
                return set(), set(), False
            if self.negation.search(p):
                continue
            for rx, name in self.compartments:
                if rx.search(p):
                    if name == "NOT_EXPRESSED":
                        return set(), set(), False
                    (hedged if is_hedged else conf).add(name)
                    break
        return conf, hedged, True

    def well(self, row: pd.Series) -> tuple[frozenset, frozenset, frozenset] | None:
        """Confident set, hedged-only set and primary set of one well; None if not expressed/empty."""
        conf, hedged, not_expressed = set(), set(), False
        for col in LOC_COLUMNS:
            v = row.get(col)
            if isinstance(v, str):
                for tok in v.split(","):
                    c, h, e = self.token(tok)
                    conf |= c
                    hedged |= h
                    not_expressed |= e is False
        if not conf:
            return None
        primary = frozenset()
        for col in ["Loc 1", "Metadata_Location"]:
            v = row.get(col)
            if isinstance(v, str):
                c, _, _ = self.token(v.split(",")[0])
                if c:
                    primary = frozenset({sorted(c)[0]})
                    break
        return frozenset(conf), frozenset(hedged - conf), primary


def text_major_change_labels(set1_set2: pd.DataFrame, vocab: Vocabulary, jaccard_threshold: float = 0.5) -> pd.DataFrame:
    """Apply the L1 rule to every Lacoste mutant construct."""
    df = set1_set2.copy()
    df["plate_key"] = df["batch"].astype(str) + "|" + df["Metadata_Plate"].astype(str)
    parsed = df.apply(vocab.well, axis=1)
    df = df[parsed.notna()].assign(_p=parsed[parsed.notna()])
    df["conf"] = df._p.str[0]
    df["primary"] = df._p.str[2]
    wt = df[df.Class == "Wild-type"]
    rows = []
    for variant, g in df[df.Class == "Mutant"].groupby("Variant"):
        w_gene = wt[wt.Gene == g.Gene.iloc[0]]
        calls, details = [], []
        for pk, gp in g.groupby("plate_key"):
            wp = w_gene[w_gene.plate_key == pk]
            if wp.empty:
                continue
            v = frozenset().union(*gp.conf)
            w = frozenset().union(*wp.conf)
            vp = frozenset().union(*gp.primary)
            wpp = frozenset().union(*wp.primary)
            primary_changed = bool(vp) and bool(wpp) and vp.isdisjoint(wpp)
            jacc = len(v & w) / len(v | w)
            calls.append(primary_changed or jacc < jaccard_threshold)
            details.append((sorted(w), sorted(v)))
        n = len(calls)
        rows.append({"lacoste_variant": variant.strip(), "n_paired_plates": n, "n_major_change_plates": int(sum(calls)),
                     "l1_call": (float(sum(calls) / n > 0.5) if n else float("nan")),
                     "lacoste_wt_locations": "; ".join("|".join(w) for w, _ in details),
                     "lacoste_variant_locations": "; ".join("|".join(v) for _, v in details)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Assemble labels for MisLocus alleles
# ---------------------------------------------------------------------------
def build_labels(alleles: list[str], authors: pd.DataFrame, l1: pd.DataFrame,
                 offsets: dict[str, int] | None = None, legacy: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per MisLocus allele that matches any Lacoste key.

    Match order: the Lacoste variant name, then the Table S1 alternative name
    (precursor numbering, e.g. F9), then a documented isoform offset. ``legacy``
    (optional) has columns ``allele, legacy_call``.
    """
    a = authors.set_index("lacoste_variant")
    t = l1.set_index("lacoste_variant")
    known = set(a.index) | set(t.index)
    alt_to_primary = {}
    if "alternative_name" in authors:
        for primary, alt in zip(authors.lacoste_variant, authors.alternative_name):
            if isinstance(alt, str) and alt not in known:
                alt_to_primary.setdefault(alt, primary)
    rows = []
    for allele in sorted(set(alleles)):
        candidates = []
        for key, kind in lacoste_keys(allele, offsets):
            candidates.append((key, kind))
            if kind == "exact" and key in alt_to_primary:
                candidates.append((alt_to_primary[key], "alternative_name"))
        for key, kind in candidates:
            if key in known:
                l0 = a.author_call.get(key, float("nan"))
                l1c = t.l1_call.get(key, float("nan"))
                rows.append({"allele": allele, "gene": allele.split("_")[0], "lacoste_variant": key, "match_type": kind,
                             "L0_author": l0, "L1_text_major_change": l1c,
                             "L0L1_combined": l0 if pd.notna(l0) else l1c,
                             "author_phenotype": a.author_phenotype.get(key),
                             "n_paired_plates": t.n_paired_plates.get(key, 0),
                             "lacoste_wt_locations": t.lacoste_wt_locations.get(key),
                             "lacoste_variant_locations": t.lacoste_variant_locations.get(key)})
                break
    out = pd.DataFrame(rows)
    if legacy is not None and not out.empty:
        out = out.merge(legacy.rename(columns={"legacy_call": "L2_legacy"}), on="allele", how="left")
    return out


def agreement(reference: pd.Series, other: pd.Series) -> dict:
    """Precision/recall/kappa of ``other`` against ``reference`` where both are labeled."""
    m = reference.notna() & other.notna()
    y, p = reference[m].astype(int), other[m].astype(int)
    tp, fp = int(((p == 1) & (y == 1)).sum()), int(((p == 1) & (y == 0)).sum())
    fn, tn = int(((p == 0) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    n = tp + fp + fn + tn
    po = (tp + tn) / n if n else float("nan")
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2 if n else float("nan")
    return {"n": n, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": tp / (tp + fp) if tp + fp else None, "recall": tp / (tp + fn) if tp + fn else None,
            "kappa": (po - pe) / (1 - pe) if n and pe != 1 else None}
