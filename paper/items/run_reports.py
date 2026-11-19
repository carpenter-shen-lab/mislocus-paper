#!/usr/bin/env python3
"""Issue #28: combined protocol-v2 reports for the regenerated paper items.

For one named report set this writes and runs, from completed score directories only:

* ``22_report_clinical.py`` per task (Šidák any-rule, strict all-rule, five predictors);
* ``32_protocol_comparison.py`` (hit rates with gene-bootstrap CIs, control validation, ClinVar
  pooled and within gene, L0_author labels);
* ``27_gene_balanced_tables.py`` (gene-macro values, within-gene clinical tests);
* ``31_localization_label_metrics.py`` (L0_author label AUROC/precision).

Report sets:
  main            every registry setting (Table 1, figures, supplement)
  t3-plan2        #4 plan 2 CellProfiler intensity-feature ablation (v2 XGB) next to CellProfiler
  t3-base         the nine paper settings, unmatched (v2 XGB, run-002 PA)
  t3-gfp          the same nine, GFP-intensity matched (#4 plan 6b; v2 XGB, PA re-called)
  t3-gfp_size     the same nine, random same-size subset (`gfp_size`: as many cells as the GFP match keeps,
                  drawn at random ignoring intensity; configs/rebuttal_b/intensity-matching-size-control.json)
  t3-4ch          the same nine, matched jointly on all four channel intensities

Each step is skipped when its output already exists, so the command is resumable.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC, WS  # noqa: E402,F401

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import registry as R  # noqa: E402

ANNOTATIONS = WS + 'data/metadata/allele_inventory.parquet'
LABELS = R.RUNS / 'issue-5/labels-frozen-2026-11-10-v2/localization_labels.csv'
PREDICTORS = ['clinvar', 'alphamissense', 'esm1b', 'revel', 'mutpred']
PLAN6B_V1 = R.RUNS / 'issue-4/plan6b/scoring'
PLAN6B_TAG = {('subcell_finetuned_vit', 'EMBED'): 'scvit', ('cytoself', 'combined'): 'cyto', ('cellprofiler', 'ALL'): 'cpall',
              ('cellprofiler', 'GFP'): 'cpgfp', ('subcell_finetuned_mae', 'EMBED'): 'scmae',
              ('subcell_portable_rbg_vit', 'EMBED'): 'sc3vit', ('subcell_portable_rbg_mae', 'EMBED'): 'sc3mae',
              ('vit', 'GFP'): 'megfp', ('vit', 'ALL'): 'meall'}
T3_SETTINGS = list(R.PAPER_ORDER)
PLAN2_V1 = R.RUNS / 'issue-4/scoring/plan2-attempt-006/scores'


def report_inputs(name: str, task: str) -> list[tuple[str, str, Path]]:
    """[(representation, channel, score root)] for one report set and task."""
    if name == 'main':
        return [(s.representation, s.channel, s.xgb if task == 'xgb' else s.pa) for s in R.task_settings(task)]
    base = {k: R.BY_KEY[k] for k in R.BY_KEY}
    if name == 'grid':  # #10 channel grid under v2 (released 3ch stands in for the new-extractor 3ch; see plan 3 consistency)
        keys = [('subcell_finetuned_vit', 'EMBED'), ('subcell_finetuned_mae', 'EMBED'), ('subcell_frozen_rybg_vit', 'EMBED'),
                ('subcell_frozen_rybg_mae', 'EMBED'), ('subcell_portable_rbg_vit', 'EMBED'), ('subcell_portable_rbg_mae', 'EMBED'),
                ('subcell_frozen_bg_vit', 'EMBED'), ('subcell_frozen_bg_mae', 'EMBED'), ('vit', 'GFP'), ('cellprofiler', 'GFP')]
        return [(r, c, base[r, c].xgb if task == 'xgb' else base[r, c].pa) for r, c in keys]
    if name == 't3-plan2':
        root = R.I28 / 'plan2-attempt-001/scores' if task == 'xgb' else PLAN2_V1
        cp = [(r, c, base[r, c].xgb if task == 'xgb' else base[r, c].pa) for r, c in [('cellprofiler', 'GFP'), ('cellprofiler', 'ALL')]]
        return cp + [(r, c, root) for r, c in [('cellprofiler_nointensity', 'GFP'), ('cellprofiler_nointensity', 'ALL'),
                                                ('cellprofiler_nogfpintensity', 'ALL')]]
    if name == 't3-base':
        return [(r, c, base[r, c].xgb if task == 'xgb' else base[r, c].pa) for r, c in T3_SETTINGS]
    if name in ('t3-gfp', 't3-gfp_size', 't3-4ch'):
        mode = name.split('-', 1)[1]
        if task == 'pa':
            return [(r, c, PLAN6B_V1 / f'{mode}-attempt-001/scores') for r, c in T3_SETTINGS]
        # v2 XGB re-scores ran one setting per runner (parallel on two GPUs).
        return [(r, c, R.I28 / f'plan6b-{mode}-{PLAN6B_TAG[r, c]}-attempt-001/scores') for r, c in T3_SETTINGS]
    raise ValueError(name)


def report_command(py: str, name: str, task: str, output: Path) -> list[str]:
    command = [py, '-I', '-B', str(ROOT / 'pipeline/reports/22_report_clinical.py'), '--task', task, '--annotations', str(ANNOTATIONS),
               '--all-rule', 'all_retained_batches', '--any-rule', 'sidak', '--predictors', *PREDICTORS, '--output', str(output)]
    for representation, channel, root in report_inputs(name, task):
        command += ['--setting', representation, channel]
        for batch in R.BATCHES:
            directory = root / task / representation / channel / batch
            if not (directory / 'evaluation.json').is_file():
                raise FileNotFoundError(f'incomplete scores: {directory}')
            command += ['--completed-input', representation, batch, str(directory)]
    return command


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--set', required=True, choices=['main', 'grid', 't3-plan2', 't3-base', 't3-gfp', 't3-gfp_size', 't3-4ch'])
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--tasks', nargs='+', default=['xgb', 'pa'])
    ap.add_argument('--skip', nargs='*', default=[], choices=['comparison', 'gene-balanced', 'label-metrics'])
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    py = sys.executable
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'CUDA_VISIBLE_DEVICES': ''}
    steps = []
    for task in a.tasks:
        steps.append((out / task, report_command(py, a.set, task, out / task)))
    reports = [(task, out / task) for task in a.tasks]
    if 'comparison' not in a.skip:
        steps.append((out / 'comparison', [py, '-I', '-B', str(ROOT / 'pipeline/reports/32_protocol_comparison.py'), '--labels', str(LABELS),
                     *[x for t, d in reports for x in ('--report', 'v2', t, str(d))], '--output', str(out / 'comparison')]))
    if 'gene-balanced' not in a.skip:
        steps.append((out / 'gene-balanced', [py, '-I', '-B', str(ROOT / 'pipeline/reports/27_gene_balanced_tables.py'),
                     *[x for t, d in reports for x in ('--report', t, str(d))], '--output', str(out / 'gene-balanced'),
                     '--ks', '1', '3', '5', '--draws', '1000', '--boot', '2000', '--perm', '2000', '--seed', '0']))
    if 'label-metrics' not in a.skip:
        steps.append((out / 'label-metrics', [py, '-B', str(ROOT / 'pipeline/reports/31_localization_label_metrics.py'), '--labels', str(LABELS),
                     '--tiers', 'L0_author', *[x for t, d in reports for x in ('--report', t, str(d))], '--output', str(out / 'label-metrics')]))
    (out / 'commands.json').write_text(json.dumps([c for _, c in steps], indent=1) + '\n')
    for target, command in steps:
        if target.exists():
            print('exists, skipped:', target, flush=True)
            continue
        print('run:', target, flush=True)
        if a.dry_run:
            continue
        with open(str(target) + '.log', 'w') as log:
            code = subprocess.call(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        print('exit', code, target, flush=True)
        if code:
            return code
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
