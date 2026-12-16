#!/usr/bin/env python3
"""Build every table and figure of the MisLocus paper from the released results, then verify them (level 1).

Reads $MISLOCUS_DATA (the dataset; results/ holds the scores, reports and intermediates), $MISLOCUS_EXPERT_LABELS (the
Lacoste-derived expert labels, made locally with labels/expert/derive_expert_labels.py) and $MISLOCUS_PAPER (the paper
source: only the held-out table text of 6-5 is read here). Writes only under $MISLOCUS_BUILD (default build/).

Steps, in the order the files were produced for the paper (paper/build/README.md lists each builder):
  1. #28 paper items (paper/items/build_paper_items.py) from results/reports; the paired-cell figure from the paper run
  1b/1c. clinical statistics on all available variants; within-gene ClinVar statistics (both checked against the released copies)
  2. post-build patches: PA floored at 0, track-3 rows, gene-balanced ClinVar column
  3. top-K figure, held-out profile (majority-of-three blinded labels), strict-rule table
  4. Table 1 profile, main tables, HPA figure, predictor bootstrap
  5. wording patches; 6. fine-tuned channel-grid rows, all-settings figures, hit-calling and predictor blocks, layout
  7. inline rows of the MAE channel grid
  8. static assets (submitted-version figures, the hand-made overview, the blinded-scoring example figure, whose builder
     needs individual rater answers): copied from paper/static with their pinned sha256
  9. verification of all 28 assets against paper/MANIFEST.json (sha256; PDFs also modulo creation date/ID)
Exit status 0 only if every asset reproduces.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
B, I, G = HERE / 'build', HERE / 'items', HERE / 'build/generators'
sys.path.insert(0, str(HERE))
STAR = '$^{*}$'


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def env(build: Path):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES='', POLARS_MAX_THREADS=os.environ.get('POLARS_MAX_THREADS', '8'),
             OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
             PYTHONHASHSEED='0', MPLBACKEND='Agg', TZ='UTC', SOURCE_DATE_EPOCH='315532800',
             MISLOCUS_BUILD=str(build), MISLOCUS_REBUTTAL_L=str(I),
             PYTHONPATH=str(ROOT / 'src'))
    for k in ('MISLOCUS_DATA', 'MISLOCUS_EXPERT_LABELS', 'MISLOCUS_PAPER'):
        if not e.get(k):
            raise SystemExit(f'set {k}')
    return e


def run(cmd, log, e, extra=None, cwd=None):
    with open(log, 'a') as fh:
        fh.write(f'\n$ {" ".join(map(str, cmd))}\n'); fh.flush()
        r = subprocess.run([str(c) for c in cmd], cwd=cwd or ROOT, stdout=fh, stderr=subprocess.STDOUT, env={**e, **(extra or {})})
    if r.returncode:
        raise SystemExit(f'step failed ({r.returncode}): {" ".join(map(str, cmd))}; see {log}')


def csv_close(a: Path, b: Path, tol=1e-9) -> bool:
    ra, rb = list(csv.reader(open(a))), list(csv.reader(open(b)))
    if len(ra) != len(rb):
        return False
    for x, y in zip(ra, rb):
        if len(x) != len(y):
            return False
        for u, v in zip(x, y):
            if u != v:
                try:
                    fu, fv = float(u), float(v)
                except ValueError:
                    return False
                if abs(fu - fv) > tol * max(1.0, abs(fu), abs(fv)):
                    return False
    return True


MANUSCRIPT_TABLES = (
    'table1-profile-main.tex',
    'table2auc-xgb-main.tex',
    'hits-screening.tex',
    'supp-submitted-revised.tex',
    'table2auc-xgb-all.tex',
    'table2auc-pa-all.tex',
    'supp-hpa.tex',
    'supp-track3.tex',
    'heldout-profile.tex',
)
FORBIDDEN_TABLE_TOKENS = ('Issue #', 'issue #', 'rebuttal', 'Submitted vs revised')


def sanitize_manuscript_tables(fig: Path) -> None:
    """Strip leading % comment headers from the 9 manuscript tables and fix Table 12's duplicate label."""
    for name in MANUSCRIPT_TABLES:
        path = fig / name
        lines = path.read_text().splitlines(keepends=True)
        while lines and lines[0].lstrip().startswith('%'):
            lines.pop(0)
        if not lines or not lines[0].startswith('\\begingroup'):
            raise AssertionError(f'{name}: expected LaTeX starting at \\begingroup, got {lines[:1]!r}')
        text = ''.join(lines)
        if name == 'supp-track3.tex':
            target = 'CellProfiler ALL, no GFP intensity & intensity features removed &'
            replacement = 'CellProfiler ALL, no GFP intensity & GFP-intensity features removed &'
            assert text.count(target) == 1, f'{name}: expected 1 match for {target!r}'
            text = text.replace(target, replacement)
        for token in FORBIDDEN_TABLE_TOKENS:
            assert token not in text, f'{name}: forbidden token {token!r} remains after sanitization'
        path.write_text(text)


def build_all(build: Path, py: str):
    from paths import WORK, FIG
    e = env(build)
    log = build / 'build.log'
    out = build / 'out'
    for d in (FIG, out, build / 'intermediate'):
        d.mkdir(parents=True, exist_ok=True)
    runs = lambda rel: Path(os.fspath(WORK + 'runs/' + rel))  # noqa: E731
    # 1. #28 items
    r28 = build / 'r28'
    run([py, I / 'build_paper_items.py', '--reports', runs('issue-28/reports/main').parent, '--output', r28], log, e)
    for sub in ('figures', 'tables'):
        for p in sorted((r28 / sub).iterdir()):
            if p.suffix in ('.pdf', '.csv', '.tex', '.png'):
                shutil.copyfile(p, FIG / p.name)
    shutil.copyfile(r28 / 'manifest.json', FIG / 'manifest.json')
    pc = runs('issue-39/paired-cells-percell-final/figures/rebuttal_v2')
    for ext in ('pdf', 'png'):
        shutil.copyfile(pc / f'paired-cells.{ext}', FIG / f'paired-cells.{ext}')
    # 1b/1c clinical statistics, checked against the released copies the later builders read
    allv = out / 'clinical-allvariants'
    run([py, B / 'clinical_allvariants.py', allv, '--check-complete-pairs'], log, e)
    for name in ('pooled.csv', 'within.csv', 'rules38-clinvar.csv'):
        if not csv_close(allv / name, runs('issue-39/clinical-allvariants') / name):
            raise SystemExit(f'clinical-allvariants/{name} differs from the released copy')
    cwg = out / 'clinical-align'
    run([py, B / 'clinvar_wg.py', cwg], log, e)
    run([py, B / 'clinical_inline_cells.py', cwg / 'inline-cells.csv', cwg / 'clinvar-wg.csv'], log, e)
    for name in ('clinvar-wg.csv', 'inline-cells.csv'):
        if not csv_close(cwg / name, runs('issue-39/clinical-align') / name):
            raise SystemExit(f'clinical-align/{name} differs from the released copy')
    # 2. post-build patches
    run([py, G / 'clip_pa_tables.py', '--write'], log, e)
    run([py, G / 'patch_pa_clip_tables.py'], log, e)
    run([py, G / 'clip_pa_track3.py', '--write'], log, e)
    run([py, B / 'track3_rows.py', FIG], log, e)
    run([py, G / 'gb_clinvar.py', '--write'], log, e)
    # 3. other builders
    run([py, G / 'plot_topk_floored.py', runs('issue-7/topk/out/topk-summary.csv'), FIG / 'topk-nested'], log, e)
    run([py, G / 'heldout_profile.py', out / 'heldout-profile-majority3'], log, e, {'LABELS': 'majority3'})
    for name in ('heldout-profile.tex', 'heldout-profile-xgb.tex', 'heldout-profile-pa.tex'):
        if (out / 'heldout-profile-majority3' / name).is_file():
            shutil.copyfile(out / 'heldout-profile-majority3' / name, FIG / name)
    run([py, G / 'build_table_38.py'], log, e)
    # 4. Table 1 profile, main tables, HPA figure, predictor bootstrap
    run([py, G / 'build_table1_profile.py'], log, e)
    run([py, G / 'build_main_tables.py'], log, e)
    run([py, G / 'build_hpa_main.py', '--check'], log, e)
    run([py, G / 'build_predictor_bootstrap.py'], log, e)
    # 5-6
    run([py, B / 'wording_patches.py', FIG], log, e)
    run([py, B / 'extend_channel_grid.py', FIG], log, e)
    run([py, G / 'build_allsettings_figures.py', FIG], log, e)
    run([py, B / 'hits_tables.py', FIG], log, e)
    run([py, B / 'predictor_tables.py', FIG], log, e)
    run([py, B / 'layout_tables.py', FIG], log, e)
    # 7. MAE channel-grid inline rows (compared with the released copies)
    (out / 'mae-rows').mkdir(parents=True, exist_ok=True)
    run([py, B / 'hpa_retrained.py', out / 'mae-rows/hpa-retrained.csv'], log, e)
    run([py, B / 'mae_inline_rows.py', out / 'mae-rows'], log, e)
    paper_dir = Path(os.environ['MISLOCUS_PAPER']) if os.environ.get('MISLOCUS_PAPER') else None
    if paper_dir is not None:
        run([py, B / 'heldout_t1_aligned.py', paper_dir / '6-5_validation_robustness.tex',
             out / 'mae-rows/heldout-t1-mae.tex', out / 'mae-rows'], log, e)
        run([py, B / 'check_inline_clinical.py', paper_dir / '6-5_validation_robustness.tex',
             cwg / 'inline-cells.csv'], log, e)
    sanitize_manuscript_tables(FIG)
    return FIG


PDF_META = re.compile(rb'/(CreationDate|ModDate) \(D:[^)]*\)|/ID \[<[0-9a-fA-F]+> ?<[0-9a-fA-F]+>\]')


def verify(fig: Path, out: Path, manifest: dict) -> list[dict]:
    paper_dir = Path(os.environ['MISLOCUS_PAPER']) if os.environ.get('MISLOCUS_PAPER') else None
    rows = []
    for a in manifest['assets']:
        f, expected = a['file'], a['sha256']
        static = HERE / 'static' / f
        new = static if static.is_file() else fig / a.get('build_name', Path(f).name)
        dst = out / f
        dst.parent.mkdir(parents=True, exist_ok=True)
        row = dict(file=f, expected=expected[:12], source='static' if static.is_file() else 'built')
        if not new.is_file():
            rows.append(row | dict(rebuilt='-', result='NOT BUILT')); continue
        shutil.copyfile(new, dst)
        got = sha(new)
        row['rebuilt'] = got[:12]
        if got == expected:
            if paper_dir is not None and f.startswith(('figures/', 'tables/')):
                mp = paper_dir / f
                if not mp.is_file():
                    row['result'] = 'MISSING IN MANUSCRIPT'
                elif sha(mp) != got:
                    row['result'] = 'DIFF (manuscript copy mismatch)'
                else:
                    row['result'] = 'exact' + (' (static, pinned sha256)' if static.is_file() else '') + ' + manuscript match'
            else:
                row['result'] = 'exact' + (' (static, pinned sha256)' if static.is_file() else '')
        elif new.suffix == '.pdf' and PDF_META.sub(b'', new.read_bytes()) == PDF_META.sub(b'', (out / '.ref' / f).read_bytes() if (out / '.ref' / f).is_file() else b'x'):
            row['result'] = 'exact modulo PDF date/ID'
        elif new.suffix == '.tex' and STAR in new.read_text():
            row['result'] = 'DIFF (check unstable significance stars)'
        else:
            row['result'] = 'DIFF'
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--build', type=Path, default=Path(os.environ.get('MISLOCUS_BUILD', ROOT / 'build')))
    ap.add_argument('--verify-only', action='store_true')
    a = ap.parse_args()
    build = a.build.resolve()
    os.environ['MISLOCUS_BUILD'] = str(build)
    if not a.verify_only:
        if build.exists():
            shutil.rmtree(build)
        build.mkdir(parents=True)
        fig = build_all(build, sys.executable)
    else:
        fig = build / 'figures/rebuttal_v2'
    rows = verify(fig, build / 'paper', json.loads((HERE / 'MANIFEST.json').read_text()))
    bad = [r for r in rows if not r['result'].startswith('exact')]
    text = '\n'.join(['| Asset | Source | Expected | Rebuilt | Result |', '|---|---|---|---|---|']
                     + [f"| `{r['file']}` | {r['source']} | `{r['expected']}` | `{r['rebuilt']}` | {r['result']} |" for r in rows]
                     + [f'\n{len(rows)} assets: {len(rows) - len(bad)} reproduce, {len(bad)} do not.']) + '\n'
    (build / 'verification.md').write_text(text)
    print(text)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
