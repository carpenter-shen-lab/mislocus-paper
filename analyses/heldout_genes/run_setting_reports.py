#!/usr/bin/env python3
"""Issue #3: protocol-v2 report set (22 per task, 32, 27, 31) for an explicit list of settings.

The commands are those of issue #28's ``paper/items/run_reports.py`` (Šidák any-rule,
``all_retained_batches`` strict rule, five predictors; 27 with ks 1 3 5, 1000 draws, 2000 bootstrap
and 2000 permutations, seed 0; 31 on tier L0_author), with the settings given here:

  --setting REP CHANNEL XGB_ROOT PA_ROOT   (ROOT contains <task>/<REP>/<CHANNEL>/<batch>/evaluation.json)

All settings of one report share the hit-cohort support. Each step is skipped when its output
exists (resumable); commands are written to OUTPUT/commands.json.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host (paper/paths.py); set MISLOCUS_DATA and
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / 'paper'))  # MISLOCUS_WORK (outputs and unreleased inputs)
from paths import WORK, RUN002, WS  # noqa: E402,F401

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ANNOTATIONS = WS + 'data/metadata/allele_inventory.parquet'   # = $MISLOCUS_DATA/manifest/alleles.parquet
LABELS = (WORK + 'runs/issue-5/labels-frozen-2026-11-10-v2/localization_labels.csv')
PREDICTORS = ['clinvar', 'alphamissense', 'esm1b', 'revel', 'mutpred']
BATCHES = ['2024_01_23_Batch_7', '2024_02_06_Batch_8', '2025_01_27_Batch_13',
           '2025_01_28_Batch_14', '2025_03_17_Batch_15', '2025_03_17_Batch_16']


def report_command(py: str, task: str, settings, output: Path) -> list[str]:
    command = [py, '-I', '-B', str(ROOT / 'pipeline/reports/22_report_clinical.py'), '--task', task, '--annotations', str(ANNOTATIONS),
               '--all-rule', 'all_retained_batches', '--any-rule', 'sidak', '--predictors', *PREDICTORS, '--output', str(output)]
    for rep, channel, xgb, pa in settings:
        root = Path(xgb if task == 'xgb' else pa)
        command += ['--setting', rep, channel]
        for batch in BATCHES:
            directory = root / task / rep / channel / batch
            if not (directory / 'evaluation.json').is_file():
                raise FileNotFoundError(f'incomplete scores: {directory}')
            command += ['--completed-input', rep, batch, str(directory)]
    return command


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--setting', nargs=4, action='append', required=True, metavar=('REP', 'CHANNEL', 'XGB_ROOT', 'PA_ROOT'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    py, out = sys.executable, a.output
    out.mkdir(parents=True, exist_ok=True)
    steps = [(out / t, report_command(py, t, a.setting, out / t)) for t in ('xgb', 'pa')]
    reports = [(t, out / t) for t in ('xgb', 'pa')]
    steps.append((out / 'comparison', [py, '-I', '-B', str(ROOT / 'pipeline/reports/32_protocol_comparison.py'), '--labels', str(LABELS),
                  *[x for t, d in reports for x in ('--report', 'v2', t, str(d))], '--output', str(out / 'comparison')]))
    steps.append((out / 'gene-balanced', [py, '-I', '-B', str(ROOT / 'pipeline/reports/27_gene_balanced_tables.py'),
                  *[x for t, d in reports for x in ('--report', t, str(d))], '--output', str(out / 'gene-balanced'),
                  '--ks', '1', '3', '5', '--draws', '1000', '--boot', '2000', '--perm', '2000', '--seed', '0']))
    steps.append((out / 'label-metrics', [py, '-B', str(ROOT / 'pipeline/reports/31_localization_label_metrics.py'), '--labels', str(LABELS),
                  '--tiers', 'L0_author', *[x for t, d in reports for x in ('--report', t, str(d))], '--output', str(out / 'label-metrics')]))
    (out / 'commands.json').write_text(json.dumps([c for _, c in steps], indent=1) + '\n')
    env = {**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'CUDA_VISIBLE_DEVICES': ''}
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
