"""Contracts for the Lacoste localization labels and label metrics (issue #5)."""

import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from prot_loc_benchmark.benchmark.label_metrics import benjamini_hochberg, hit_metrics, label_metrics_table, rank_metrics
from prot_loc_benchmark.benchmark.localization_labels import (Vocabulary, agreement, author_calls, build_labels,
                                                              lacoste_keys, read_xlsx_sheet, text_major_change_labels)

CONFIG = json.loads((Path(__file__).parents[1] / "configs/analysis/localization_labels.json").read_text())
VOCAB = Vocabulary(CONFIG["vocabulary"])


def write_xlsx(path, sheet, rows):
    """Tiny xlsx with inline strings and numbers."""
    def cell(ci, ri, v):
        ref = chr(65 + ci) + str(ri)
        if v is None:
            return ""
        if isinstance(v, (int, float)):
            return f'<c r="{ref}"><v>{v}</v></c>'
        return f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>'
    data = "".join(f'<row r="{ri}">' + "".join(cell(ci, ri, v) for ci, v in enumerate(r)) + "</row>"
                   for ri, r in enumerate(rows, start=1))
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook {ns}><sheets><sheet name="Other" sheetId="1" r:id="rId1"/>'
                                      f'<sheet name="{sheet}" sheetId="2" r:id="rId2"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Target="worksheets/sheet1.xml"/><Relationship Id="rId2" Target="worksheets/sheet2.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet {ns}><sheetData><row r="1"><c r="A1" t="inlineStr"><is><t>x</t></is></c></row></sheetData></worksheet>')
        z.writestr("xl/worksheets/sheet2.xml", f'<worksheet {ns}><sheetData>{data}</sheetData></worksheet>')


class Matching(unittest.TestCase):
    def test_three_to_one_letter(self):
        self.assertEqual(lacoste_keys("PMP22_Leu80Pro"), [("PMP22 L80P", "exact")])

    def test_isoform_offset_is_secondary(self):
        self.assertEqual(lacoste_keys("IMPDH1_Arg273Pro", {"IMPDH1": 36}),
                         [("IMPDH1 R273P", "exact"), ("IMPDH1 R309P", "isoform_offset")])

    def test_unparseable_alleles(self):
        for a in ["PMP22", "MVK_Thr243IIe", "ALKT1151M", "WTPMP22"]:
            self.assertEqual(lacoste_keys(a), [])

    def test_exact_preferred_and_labels_assembled(self):
        authors = pd.DataFrame({"lacoste_variant": ["IMPDH1 R309P", "PMP22 L80P", "GENE A1B"],
                                "author_call": [1.0, 1.0, np.nan], "author_phenotype": ["x", "PM>ER", None]})
        l1 = pd.DataFrame({"lacoste_variant": ["GENE A1B", "PMP22 L80P"], "n_paired_plates": [1, 2], "n_major_change_plates": [1, 2],
                           "l1_call": [1.0, 1.0], "lacoste_wt_locations": ["a", "b"], "lacoste_variant_locations": ["c", "d"]})
        out = build_labels(["IMPDH1_Arg273Pro", "PMP22_Leu80Pro", "GENE_Ala1Asx", "OTHER_Ala2Gly"], authors, l1, {"IMPDH1": 36})
        out = out.set_index("allele")
        self.assertEqual(out.loc["IMPDH1_Arg273Pro", "match_type"], "isoform_offset")
        self.assertEqual(out.loc["PMP22_Leu80Pro", "L0L1_combined"], 1.0)
        self.assertNotIn("OTHER_Ala2Gly", out.index)

    def test_table_s1_alternative_name(self):
        authors = pd.DataFrame({"lacoste_variant": ["F9 C124Y"], "alternative_name": ["F9 C170Y"],
                                "author_call": [0.0], "author_phenotype": [None]})
        l1 = pd.DataFrame(columns=["lacoste_variant", "n_paired_plates", "n_major_change_plates", "l1_call",
                                   "lacoste_wt_locations", "lacoste_variant_locations"])
        out = build_labels(["F9_Cys170Tyr"], authors, l1).set_index("allele")
        self.assertEqual(out.loc["F9_Cys170Tyr", "lacoste_variant"], "F9 C124Y")
        self.assertEqual(out.loc["F9_Cys170Tyr", "match_type"], "alternative_name")
        self.assertEqual(out.loc["F9_Cys170Tyr", "L0_author"], 0.0)


class Vocab(unittest.TestCase):
    def test_typos_and_synonyms_merge(self):
        for tok in ["nucleoplasm", "nuceloplasm", "nucleioplasm", "nucleus"]:
            self.assertEqual(VOCAB.token(tok)[0], {"nucleus"})
        self.assertEqual(VOCAB.token("pm")[0], {"plasma membrane"})
        self.assertEqual(VOCAB.token("spots in cytoplasm")[0], {"foci/aggregates"})

    def test_hedges_negations_and_expression(self):
        self.assertEqual(VOCAB.token("er?"), (set(), {"er"}, True))
        self.assertEqual(VOCAB.token("not nucleoli")[0], set())
        self.assertIs(VOCAB.token("not exppressed")[2], False)


def wells(rows):
    base = {c: None for c in ["Loc 1", "Loc 2", "Loc 3", "Loc 4", "Loc 5", "Loc 6", "Loc 7", "Metadata_Location"]}
    return pd.DataFrame([base | {"batch": "B", "Metadata_Plate": p, "Gene": "G", "Class": cls, "Variant": var, "Loc 1": loc}
                         for p, cls, var, loc in rows])


class TextRule(unittest.TestCase):
    def test_same_plate_pairing_and_majority(self):
        df = wells([("p1", "Wild-type", "G", "plasma membrane, golgi"), ("p1", "Mutant", "G A1B", "er"),
                    ("p2", "Wild-type", "G", "plasma membrane, golgi"), ("p2", "Mutant", "G A1B", "er"),
                    # minor change only on its own plate; a different plate's WT must not be used
                    ("p1", "Mutant", "G C2D", "plasma membrane, golgi, vesicles"),
                    ("p3", "Wild-type", "G", "cytoplasm"), ("p4", "Mutant", "G E3F", "er")])
        out = text_major_change_labels(df, VOCAB).set_index("lacoste_variant")
        self.assertEqual(out.loc["G A1B", "l1_call"], 1.0)
        self.assertEqual(out.loc["G A1B", "n_paired_plates"], 2)
        self.assertEqual(out.loc["G C2D", "l1_call"], 0.0)
        self.assertTrue(np.isnan(out.loc["G E3F", "l1_call"]))

    def test_tie_is_negative(self):
        df = wells([("p1", "Wild-type", "G", "cytoplasm"), ("p1", "Mutant", "G A1B", "er"),
                    ("p2", "Wild-type", "G", "cytoplasm"), ("p2", "Mutant", "G A1B", "cytoplasm")])
        self.assertEqual(text_major_change_labels(df, VOCAB).l1_call.item(), 0.0)


class Xlsx(unittest.TestCase):
    def test_reads_named_sheet_and_author_calls(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.xlsx"
            write_xlsx(p, "Variant annotation", [["Gene", "Variant", "Mislocalized", "Mislocalization phenotype"],
                                                 ["G", "G A1B ", 1, "PM>ER"], ["G", "G C2D", 0, None], ["G", "G E3F", None, None]])
            self.assertEqual(read_xlsx_sheet(p, "Variant annotation").shape, (3, 4))
            calls = author_calls(p).set_index("lacoste_variant")
            self.assertEqual(calls.loc["G A1B", "author_call"], 1.0)
            self.assertTrue(np.isnan(calls.loc["G E3F", "author_call"]))
            with self.assertRaises(KeyError):
                read_xlsx_sheet(p, "missing")


class Metrics(unittest.TestCase):
    def test_rank_metrics_perfect_and_estimability(self):
        y = [1, 1, 0, 0, 0, 0]
        r = rank_metrics(y, [.9, .8, .1, .2, .3, .4], ["a", "b", "c", "d", "e", "f"], n_boot=200, n_perm=200)
        self.assertEqual(r["AUROC"], 1.0)
        self.assertEqual(r["AP"], 1.0)
        self.assertLess(r["AUROC_perm_p"], .2)
        self.assertFalse(rank_metrics([1, 0, 0], [1, 0, 0], ["a", "b", "c"])["estimable"])

    def test_hit_metrics_confusion(self):
        r = hit_metrics([1, 1, 0, 0], [True, False, True, False], ["a", "a", "b", "c"], n_boot=50)
        self.assertEqual((r["TP"], r["FP"], r["FN"], r["TN"]), (1, 1, 1, 1))
        self.assertEqual(r["precision"], .5)
        self.assertEqual(r["recall"], .5)

    def test_bh(self):
        self.assertEqual(benjamini_hochberg([0.01, 0.04, None]), [0.02, 0.04, None])

    def test_table_joins_on_allele_and_drops_unlabeled(self):
        summ = pd.DataFrame({"representation": "r", "channel": "c", "cohort": "any_available",
                             "allele": ["G_Ala1Gly", "G_Ala2Gly", "H_Ala1Gly", "H_Ala2Gly", "K_Ala1Gly"],
                             "mean_score": [.9, .2, .8, .1, .5], "hit": [True, False, True, False, True]})
        labels = pd.DataFrame({"allele": ["G_Ala1Gly", "G_Ala2Gly", "H_Ala1Gly", "H_Ala2Gly", "K_Ala1Gly"],
                               "gene": ["G", "G", "H", "H", "K"], "L0_author": [1, 0, 1, 0, np.nan]})
        t = label_metrics_table(summ, labels, ["L0_author"], "xgb", n_boot=50, n_perm=50)
        self.assertEqual(t.n.item(), 4)
        self.assertEqual(t.AUROC.item(), 1.0)
        self.assertEqual(t.positive_hits.item(), "G_Ala1Gly;H_Ala1Gly")

    def test_agreement_kappa(self):
        a = agreement(pd.Series([1, 0, 1, 0, None]), pd.Series([1, 0, 0, 0, 1]))
        self.assertEqual(a["n"], 4)
        self.assertAlmostEqual(a["kappa"], 0.5)


if __name__ == "__main__":
    unittest.main()
