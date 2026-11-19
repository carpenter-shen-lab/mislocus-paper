#!/usr/bin/env python3
"""Issue #28: figures-only manuscript build under protocol T4 v2.

Copies the release-candidate manuscript (read-only source) into a new directory, swaps only the
figure/table inputs (and their float captions, which describe the swapped content), and appends a
clearly marked rebuttal appendix with the new supplementary items. The paper body text is not
edited. Optionally compiles with pdflatex + bibtex.

Layout of the output (mirrors the release candidate, whose sources reference ``../figures``):
  OUT/manuscript/...   OUT/figures/...   OUT/frozen-results/hpa/summary.tex
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

RC = (RC + '')
V2 = 'protocol T4 v2 (\\v{S}id\\\'ak any-batch rule, XGB eligibility, controls filtered like variants)'


def replace(path: Path, old: str, new: str):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f'{path.name}: expected exactly one match for {old[:60]!r}')
    path.write_text(text.replace(old, new))


def table_float(label, caption, body, size='\\tiny', same_number=False):
    keep = '\\addtocounter{table}{-1}\n' if same_number else ''
    return (f'\\begin{{table*}}[t]\n\\centering\n{size}\n{keep}\\caption{{{caption}}}\n\\label{{{label}}}\n'
            f'\\resizebox{{\\textwidth}}{{!}}{{%\n{body}}}\n\\end{{table*}}\n')


def build(items: Path, out: Path):
    if out.exists():
        raise FileExistsError(out)
    shutil.copytree(RC / 'manuscript', out / 'manuscript', ignore=shutil.ignore_patterns('build'))
    shutil.copytree(items / 'figures', out / 'figures')
    tables = items / 'tables'
    m = out / 'manuscript'
    tdir = m / 'figures' / 'v2'
    shutil.copytree(tables, tdir)
    (out / 'frozen-results/hpa').mkdir(parents=True)
    # Supplementary HPA numbers table: the release candidate inputs ../frozen-results/hpa/summary.
    shutil.copy2(tables / 'supp-hpa.tex', out / 'frozen-results/hpa/summary.tex')

    # ---- Table 1 (main text): split into 1a and 1b.
    (m / 'sections/table_xbt_hit_rate.tex').write_text(
        table_float('tab:xgb_hit_rates_t4_gfp',
                    '\\textbf{(a) Mislocalization detection, controls and Lacoste labels across representation settings, ' + V2 + '.} '
                    'Rows are grouped into adapted, frozen and trivial-baseline settings. Score: gene-macro mean XGB AUROC / PA '
                    '\\texttt{mAP\\_norm} (any-available cohort: 980 XGB, 993 PA alleles); for the well-level cell-count '
                    'baseline the score is an $|\\log_2|$ abundance ratio, not an AUROC.Hits: \\v{S}id\\\'ak any-batch hit rate, pooled '
                    'and gene-macro with gene-bootstrap 95\\% CI (2000 resamples). Ctrl: hit rate of paired NC/PC control units under the '
                    'same rule. Lacoste L0: authors\' Table S1 positives called (of 9), precision of hits on L0-labelled alleles, and '
                    'AUROC of the continuous score against the labels. Table~1 is split in two for width; part (b) gives ClinVar agreement.',
                    '\\input{figures/v2/table1a}\n') +
        table_float('tab:xgb_hit_rates_t4_gfp_b',
                    '\\textbf{(b) Agreement of \\v{S}id\\\'ak hit calls with ClinVar P/LP vs B/LB classifications, ' + V2 + '.} '
                    'Complete-pair cohort (892 XGB, 912 PA alleles). Fisher: one-sided enrichment, BH across all settings of the '
                    'table. Within-gene: hit/label association with labels permuted within gene (2000 permutations), BH across settings. '
                    'PA for the single-feature intensity baseline is degenerate and not shown; the cell-count baselines have no PA.',
                    '\\input{figures/v2/table1b}\n', same_number=True))
    # ---- Fig. 3: v2 violins, all settings; stacked full width.
    replace(m / 'sections/figure_pb_split.tex',
            '\\includegraphics[width=.49\\textwidth]{../figures/clinical-xgb.pdf}\\hfill\n\\includegraphics[width=.49\\textwidth]{../figures/clinical-pa.pdf}',
            '\\includegraphics[width=.98\\textwidth]{../figures/clinical-xgb.pdf}\\\\\n\\includegraphics[width=.98\\textwidth]{../figures/clinical-pa.pdf}')
    replace(m / 'sections/figure_pb_split.tex', 'Regenerated distributions use the ANY-available shared cohort',
            'Protocol T4 v2 scores of every setting (top XGB, bottom PA) in the complete-pair cohort; daggers mark the within-gene '
            'test (score AUROC stratified by gene, labels permuted within gene, BH; \\dag\\dag\\dag~$q<0.001$, \\dag\\dag~$q<0.01$, '
            '\\dag~$q<0.05$). Distributions use')
    # ---- Table 2: predictors, XGB and PA blocks with within-gene BH p.
    (m / 'sections/table_predictors.tex').write_text(
        table_float('tab:predictors',
                    '\\textbf{Agreement between \\v{S}id\\\'ak imaging hit calls and four sequence-based variant-effect predictors, ' + V2 + '.} '
                    'Top: XGB; bottom: PA. Complete-pair cohort. For each binarized predictor, $F_1$ measures agreement with pathogenic '
                    'labels, $p_\\text{BH}$ is the BH-corrected one-sided Fisher enrichment $p$-value, and within $p_\\text{BH}$ is the '
                    'within-gene permutation test (labels permuted within gene), BH across settings.',
                    '\\input{figures/v2/table2-xgb}\n\\vspace{2pt}\n\\input{figures/v2/table2-pa}\n'))
    # ---- Fig. 4 caption: CI panel, sperm-tail flags, settings.
    replace(m / 'sections/figure4.tex', 'Counts label measured genes, not cells or independent replicate experiments.',
            'Counts label measured genes, not cells or independent replicate experiments. Rows include the frozen 4-channel and '
            '2-channel SubCell, DINOv3 and intensity baselines (HPA is protocol-independent); the right panel gives the mean display '
            'score with a gene-bootstrap 95\\% CI (2000 resamples). Daggers mark the three sperm-tail locations, which share genes; '
            'see the supplementary HPA table for the 18-location sensitivity.')
    # ---- Supplement floats.
    s = m / '6-4_supp_results.tex'
    replace(s, '\\input{figures/main_results/rep_all/axis8_combined_empirical__combined_xgb_pa_t4_gfp_only}',
            '\\resizebox{\\textwidth}{!}{\\input{figures/v2/supp-strict}}')
    replace(s, 'Regenerated complete-pair hit and clinical results. A hit requires both batches within at least one complete biological pair; PA also requires its batch-specific BH criterion.',
            'Strict rule under ' + V2 + ': a hit requires the per-batch p95 in every retained batch of the complete pairs (892 XGB, '
            '912 PA alleles); PA also requires its batch-specific BH criterion. Gene-macro rates with gene-bootstrap 95\\% CIs; Ctrl = '
            'control-unit hit rate under the same rule.')
    replace(s, 'Regenerated Batch 13 experimental and control score distributions. Dashed lines show the independently checked numerical thresholds.',
            'Batch 13 experimental and control score distributions under protocol v2. XGB controls are the eligible calibration '
            'population (filtered like variants). Dashed: per-batch p95 (alleles scored in one batch); dotted: \\v{S}id\\\'ak threshold '
            'for alleles scored in two batches.')
    # SHAP control-model figure: same panels, recomputed on the v2 control population (control_shap.py).
    replace(s, 'Regenerated CPU control-model TreeSHAP association summaries. Feature importance identifies model associations and does not establish causal technical confounding.',
            'CPU control-model TreeSHAP summaries recomputed on the protocol-v2 control population (Batch 13, T4, CellProfiler '
            'GFP and ALL control classifiers with CPU AUROC $\\geq$ 0.90; classifier bootstrap, 10,000 draws, seed 42). Feature '
            'importance identifies model associations and does not establish causal technical confounding.')
    replace(s, '\\includegraphics[width=.8\\textwidth]{../figures/topk.pdf}', '\\includegraphics[width=.9\\textwidth]{../figures/topk-nested.pdf}')
    text = s.read_text()
    start = text.index('\\caption{Regenerated CPU-ranking feature-subset derivative.')
    end = text.index('\\label{fig:supp_axis5_topk}')
    s.write_text(text[:start] + '\\caption{Nested, non-circular top-$K$ feature subsets: XGB importance is ranked on training folds only, '
                 'and PA is re-scored on the top-$K$ features (lines) and on 20 random $K$-subsets (bands, 2.5--97.5\\%); dashed lines '
                 'are the full feature set. Left: PA gene-macro normalized mAP; right: PA \\v{S}id\\\'ak hit rate. Replaces the earlier '
                 'curve, whose ranking used the evaluated data.}\n' + text[end:])
    replace(s, 'Regenerated Pearson correlations on fixed shared ANY-available score populations: 931 XGBoost alleles and 993 PA alleles.',
            'Pearson correlations of protocol-v2 scores on the shared any-available populations of all settings: 980 XGBoost alleles '
            'and 993 PA alleles.')
    replace(s, '\\includegraphics[width=.49\\textwidth]{../figures/correlation-xgb.pdf}\\hfill\n\\includegraphics[width=.49\\textwidth]{../figures/correlation-pa.pdf}',
            '\\includegraphics[width=.49\\textwidth]{../figures/correlation-xgb.pdf}\\hfill\n\\includegraphics[width=.49\\textwidth]{../figures/correlation-pa.pdf}')
    replace(s, '\\input{figures/main_results/rep_all/axis9_combined_predictors__summary__combined_t4_gfp_only}',
            '\\resizebox{\\textwidth}{!}{\\input{figures/v2/supp-predictors-strict-xgb}}\\\\[2pt]\n\\resizebox{\\textwidth}{!}{\\input{figures/v2/supp-predictors-strict-pa}}')
    replace(s, 'Regenerated sequence-predictor agreement under complete-pair aggregation, with the same declared label rules and correction families as the primary results.',
            'Sequence-predictor agreement under the strict complete-pair rule, ' + V2 + '. Top XGB, bottom PA; within $p_\\text{BH}$: '
            'within-gene permutation test.')
    replace(s, 'Regenerated HPA T4 summary. All 27 tested locations are included in BH before the 21-location measured-support display filter.',
            'HPA T4 summary for all settings with gene-bootstrap 95\\% CIs (2000 resamples) and the sensitivity without the three '
            'sperm-tail locations. All 27 tested locations are included in BH before the 21-location measured-support display filter.')
    replace(s, '\\input{../frozen-results/hpa/summary}', '\\resizebox{\\textwidth}{!}{\\input{../frozen-results/hpa/summary}}')
    # ---- Rebuttal appendix.
    (m / 'rebuttal_appendix.tex').write_text(REBUTTAL_APPENDIX)
    replace(m / '6_appendix.tex', '\\input{6-4_supp_results}', '\\input{6-4_supp_results}\n\n\\input{rebuttal_appendix}')
    replace(m / 'main.tex', 'Separate release candidate, 27 October 2026. Author review pending; installation acceptance is recorded separately.',
            'Figures-only rebuild under protocol T4 v2 for the rebuttal (issue \\#28). The text is unchanged from the 27 October 2026 '
            'release candidate; only figure/table inputs were swapped and a rebuttal appendix added.')


REBUTTAL_APPENDIX = r"""% ===================== Rebuttal appendix (issue #28) =====================
\clearpage
\subsection{Rebuttal supplement: protocol T4 v2 analyses}
\label{app:rebuttal_v2}
\noindent\fbox{\parbox{.97\linewidth}{\small\textbf{Rebuttal material.} Items in this subsection were added for the rebuttal.
All use protocol T4 v2 (\v{S}id\'ak any-batch rule; XGB folds on at least two of T1--T3, imbalance cap 5:1, controls filtered
like variants). PA and HPA scores are protocol-independent and were re-called, not re-scored.}}

\begin{table*}[t]\centering\tiny
\caption{\textbf{v1 vs v2 sensitivity (nine paper settings).} Hit rates (\%) in the any-available cohort: v1 lenient (as in the
original paper), v1 with the \v{S}id\'ak rule, v2 \v{S}id\'ak, and v2 strict (complete pairs). ClinVar $F_1$ (complete pairs) and
Lacoste L0 positives called (of 9) under v1 lenient and v2 \v{S}id\'ak. PA scores are unchanged between v1 and v2; only the
hit rule differs.}
\label{tab:rebuttal_v1_v2}
\resizebox{\textwidth}{!}{\input{figures/v2/supp-v1-v2}}
\end{table*}

\begin{table*}[t]\centering\tiny
\caption{\textbf{Gene-balanced (macro) vs pooled reporting.} Any-available cohort; hit rates (\%) with gene-bootstrap 95\% CIs;
rank change pooled$\to$gene-macro across all settings; score metrics pooled and gene-macro. Pooled values weight genes with many
alleles (e.g.\ CCM2, 161 alleles) heavily; gene-macro values weight each reference gene equally.}
\label{tab:rebuttal_gene_balanced}
\resizebox{\textwidth}{!}{\input{figures/v2/supp-gene-balanced}}
\end{table*}

\begin{table*}[t]\centering\tiny
\caption{\textbf{Agreement with the authors' Lacoste localization labels (tier L0\_author).} Any-available cohort; 9 positive and
55 negative labelled alleles. + / $-$ called: labelled positives / negatives called as \v{S}id\'ak hits. AUROC of the continuous
score with bootstrap 95\% CI; AP: average precision.}
\label{tab:rebuttal_lacoste}
\resizebox{\textwidth}{!}{\input{figures/v2/supp-lacoste}}
\end{table*}

\begin{table*}[t]\centering\tiny
\caption{\textbf{Track 3: intensity-controlled evaluation, all nine paper settings.} Plan 6b: reference and variant cells
matched on GFP intensity; the random same-size subset control (\texttt{gfp\_size}: in every matching unit as many cells as the
GFP match keeps, drawn at random and ignoring intensity), which separates the effect of intensity from that of cell loss; and
matching jointly on all four channel intensities. Plan 2: CellProfiler with intensity features removed. XGB under protocol v2; PA
uses the plan scores re-called under the \v{S}id\'ak rule. Each condition is reported on its own shared cohort ($n$). Pooled hit
rate and gene-macro rate with gene-bootstrap 95\% CI.}
\label{tab:rebuttal_track3}
\resizebox{\textwidth}{!}{\input{figures/v2/supp-track3}}
\end{table*}

\begin{table*}[t]\centering\small
\caption{\textbf{Track 2: held-out-gene fine-tuning.} SubCell ViT fine-tuned with 24 reference genes held out, compared with the
paper model (seed 42), two further seeds and frozen SubCell. Complete-pair cohort, protocol v2; score CI: gene bootstrap.
DiD: (held-out minus seen) median-score difference relative to seed 42, with 95\% CI.}
\label{tab:rebuttal_heldout}
\resizebox{\textwidth}{!}{\input{figures/v2/supp-heldout}}
\end{table*}

\begin{figure*}[t]\centering
\includegraphics[width=.98\textwidth]{../figures/lacoste-xgb.pdf}\\
\includegraphics[width=.98\textwidth]{../figures/lacoste-pa.pdf}
\caption{\textbf{Imaging scores split by the authors' Lacoste localization labels} (original Fig.~8, regenerated). Protocol-v2
any-available scores of every setting (top XGB AUROC, bottom PA \texttt{mAP\_norm}) for the 9 L0\_author positives (mislocalized)
and 55 negatives; black bars mark medians, a star marks a BH-corrected Mann--Whitney $q<0.05$, and the number under each pair is
the label AUROC.}
\label{fig:supp_lacoste_recall}
\end{figure*}

\begin{figure*}[t]\centering
\includegraphics[width=.98\textwidth]{../figures/channel-attribution.pdf}
\caption{\textbf{Protein-channel attribution of \v{S}id\'ak hits} (any-available cohort: 980 XGB, 993 PA alleles). Left: hit overlap
between the protein-channel (GFP) and all-channel (ALL) settings of CellProfiler and MorphEM. Middle: ClinVar P/LP share of each
hit group with gene-bootstrap 95\% CIs. Right: CellProfiler ALL XGB gain share by feature family for each hit group.}
\label{fig:rebuttal_channel_attribution}
\end{figure*}

\begin{table*}[t]\centering\small
\caption{\textbf{CellProfiler ALL XGB gain share by feature family and GFP/ALL hit group} (any-available cohort, \v{S}id\'ak hits;
classifiers refitted on CPU with the v2 classifier identities). Mean share of a classifier's total gain, averaged over each
allele's classifiers and then over the group's alleles; gene-bootstrap 95\% CIs.}
\label{tab:rebuttal_channel_importance}
\resizebox{\textwidth}{!}{\input{figures/v2/supp-channel-importance}}
\end{table*}

\begin{figure*}[t]\centering
\includegraphics[width=.98\textwidth]{../figures/paired-cells.pdf}
\caption{\textbf{Paired reference/variant single-cell panels} for the Lacoste L0 positives (GFP channel, all batches), with
protocol-v2 hit calls. Cell selection and crop identities are in the companion data CSV.}
\label{fig:rebuttal_paired_cells}
\end{figure*}
"""


def compile_pdf(out: Path) -> dict:
    m = out / 'manuscript'
    build = m / 'build'
    build.mkdir()
    for n in ['texmf-var', 'texmf-config']:
        (build / n).mkdir()
    env = {**os.environ, 'TEXMFVAR': str(build / 'texmf-var'), 'TEXMFCONFIG': str(build / 'texmf-config')}
    latex, bib = shutil.which('pdflatex'), shutil.which('bibtex')
    if not latex or not bib:
        return {'status': 'latex_unavailable'}
    cmd = [latex, '-no-shell-escape', '-interaction=nonstopmode', '-halt-on-error', '-file-line-error', '-output-directory=build', 'main.tex']
    codes = []
    with (build / 'commands.log').open('w') as log:
        for argv in [cmd, [bib, 'build/main'], cmd, cmd, cmd]:
            codes.append(subprocess.call(argv, cwd=m, env=env, stdout=log, stderr=subprocess.STDOUT))
    text = (build / 'main.log').read_text(errors='replace')
    return {'status': 'compiled' if codes[-1] == 0 and (build / 'main.pdf').is_file() else 'failed', 'exit_codes': codes,
            'undefined': [l for l in text.splitlines() if 'undefined' in l.lower()][:20],
            'overfull': len([l for l in text.splitlines() if l.startswith('Overfull')])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--items', type=Path, required=True, help='build_paper_items.py output (figures/, tables/)')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--compile', action='store_true')
    a = ap.parse_args()
    build(a.items, a.output)
    result = compile_pdf(a.output) if a.compile else {'status': 'not_compiled'}
    (a.output / 'build-result.json').write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result, indent=1))
    return 0 if result['status'] in ('compiled', 'not_compiled') else 1


if __name__ == '__main__':
    raise SystemExit(main())
