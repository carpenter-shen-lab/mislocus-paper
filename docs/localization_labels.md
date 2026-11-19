# External localization labels (Lacoste et al. 2024)

These labels test whether MisLocus scores and hit calls agree with an independent
localization screen, as reviewer xUqL asked (Q1). Source: Lacoste et al., *Cell*
187:6725 (2024), doi:10.1016/j.cell.2024.09.003, PMID 39353438. The screen
transiently expressed C-terminally 3xFLAG-V5-tagged reference (WT) and variant
ORFs in HeLa cells (96-well plates, fixed after 48 h). It imaged anti-FLAG
immunofluorescence with Hoechst, concanavalin A and MitoTracker markers (confocal,
63x, 25 fields × 3 z-planes per well). Two observers annotated localization by eye,
and a CellProfiler pipeline scored each variant against its reference.

### How the authors made their call (paper, p. 6727 and STAR Methods)
1. **Primary screen** (one replicate):
   - Constructs not detected (11%, over 90% of them for technical reasons such as poor transfection) were left out.
   - Two observers independently annotated the compartments of each reference and variant (95% overlap between observers).
2. **Candidate hits** came from either of two routes:
   - *Visual:* either observer saw a localization pattern different from the reference protein. These were graded high-consistency (>50% of cells) or low-consistency (<50%).
   - *Computational:* the impact score, (1 − r)/2 between WT and variant well-level CellProfiler profiles **on the same plate**, computed on the tagged-protein channel (340 features), the other channels, or all channels. The main text does not state the hit cutoff.
3. **Validation:** every candidate was re-arrayed and tested in a second, independent round of transfection and immunofluorescence, analysed with the same parameters. Only variants that passed are "final mislocalized hits" (`Mislocalized = 1`).
4. **Result:**
   - 250 of the 2,280 imaged variants (11%) are mislocalized, in 152 genes; 2,030 are normally localized (`0`).
   - Variants without a call (not detected or not assessed) are `NA` (1,168).
   - `Mislocalization phenotype` records the change as "reference compartment > variant compartment".
5. **Robustness the authors report:**
   - in 49–73% of 91 constructs tested in HeLa, RPE-1 and U2OS, localization was identical or differed only in its distribution across compartments;
   - in 72% of 50 constructs tagged at the N vs C terminus, localization was identical or differed only in distribution.

**What this means for us:** the label is an expert call made on images and confirmed in a second experiment. It is not ground truth. It uses a different tag, cell line and readout from MisLocus. Its sensitivity is limited by eye for subtle or partial-penetrance changes, partly compensated by the impact-score route.

Configuration: `configs/analysis/localization_labels.json`. All rules are fixed
there before any score is joined.

## Sources (fetched by URL and checked against the pinned sha256)

| Source | Content | License |
|---|---|---|
| `set1_set2.csv`, Cell Painting Gallery cpg0026 | Per-well free-text localization annotations (`Loc 1–7`, `Metadata_Location`): 6,789 wells, 1,369 genes | CC0 |
| Table S1 (`mmc1.xlsx`), sheet "Variant annotation" | The authors' final per-variant call, `Mislocalized` (250 = 1, 2,030 = 0, 1,168 = NA), and `Mislocalization phenotype` ("WT loc > variant loc") | Elsevier copyright; downloaded at build time, **never committed** |

## Label tiers

| Tier | Definition | Role |
|---|---|---|
| **L0_author** | The authors' call (see above). A variant became a candidate if either of two observers saw a difference from the reference protein, or if the same-plate CellProfiler impact score flagged it. A `1` had to hold up in an independent re-test. | Primary |
| **L1_text_major_change** | A rule applied to the per-well text, described below. | Secondary: broader gene coverage where L0 is NA |
| **L0L1_combined** | L0 where available, otherwise L1. | Sensitivity |
| **L2_legacy** | The April 2026 `00e` label: any word difference between the variant and WT word sets pooled over all wells. | Continuity with the manuscript only |

**The L1 rule:**
1. A controlled vocabulary maps about 266 free-text terms to 14 compartments. It fixes typos (nucleoplasm/nuceloplasm/nucleioplasm → nucleus), maps abbreviations (pm → plasma membrane) and merges foci, spots and aggregates.
2. Hedged terms ("?", "or", "some", "mostly") are *uncertain*, and negations ("not nucleoli") are dropped.
3. The variant is compared with WT wells **on the same plate**. A plate shows a *major change* if the primary compartment differs, or if the Jaccard index of the confident compartment sets is below 0.5.
4. The label is 1 if a strict majority of paired plates show a major change, and 0 otherwise.

Against L0 over all 2,081 Lacoste variants that have both labels, L1 has kappa 0.46 (precision 0.51, recall 0.54). For comparison, the legacy rule applied to all Lacoste variants has kappa about 0.2. Most of the legacy noise comes from pooling across plates and counting any minor difference, not from spelling.

## Matching

A MisLocus allele `SYMBOL_Aaa123Bbb` becomes `SYMBOL A123B`. It is matched, in this order:

1. to the Lacoste `Variant` string;
2. to the authors' Table S1 `Variant (alternative)` name, which gives alternative residue numbering for 363 variants. For example, F9 C170Y in MisLocus is the authors' F9 C124Y, because F9 numbering differs by the 46-residue pre-pro sequence;
3. to the key shifted by a documented isoform offset. Only IMPDH1 has one: MisLocus numbering follows UniProt P20839-3 and Lacoste follows P20839-6, which is +36.

Unlabeled variants are **not negatives**.

## Running

```bash
python pipeline/reports/30_build_localization_labels.py \
  --source-dir <cache outside repo> \
  --alleles <report>/xgb/allele_summary.parquet <report>/pa/allele_summary.parquet \
  [--legacy-labels bench_alleles_lacoste_locations.csv] \
  --output <labels dir>
python pipeline/reports/31_localization_label_metrics.py \
  --labels <labels dir>/localization_labels.csv \
  --report xgb <xgb hit-cohort report> --report pa <pa hit-cohort report> \
  --output <metrics dir>
```

`31` reports, for each task × setting × cohort × tier:
- n positive and negative, n genes, and n genes with a positive;
- AUROC and AP of the allele mean score, with **gene-clustered bootstrap** 95% CIs. Whole genes are resampled, because variants of one gene are not independent;
- the AP baseline (prevalence), a one-sided label-permutation p-value for AUROC, and a Mann–Whitney U test with BH correction across settings;
- TP/FP/FN/TN, precision, recall, specificity and F1 of the calibrated hit calls of that cohort, with bootstrap CIs, plus the list of positives that are hits.

## Known limits

- **Few positives.** In the six-batch scored set, L0 has 9 positives in 4 genes (PMP22, RPS19, RP2, NR0B1). Of the 13 author positives among MisLocus variants, 4 have no score:
  - MVK_Asn301Thr and STXBP1_Met443Arg exist only in batches B11/B12;
  - NF2_Leu535Pro: the NF2 WT was imaged only in B7/B8, but the variants only in B13/B14;
  - ALK_Arg1275Gln is imaged as a positive control.
  - IMPDH1 has no WT in any batch, so the isoform-offset matches have no scores either.
- **The labels come from a different assay** (HeLa, by eye). Agreement measures concordance with an external screen, not ground truth. An author `0` with a MisLocus hit is ambiguous: it could be a subtle shift, a morphology change or an intensity change. Intensity is addressed by the controls in #4.
