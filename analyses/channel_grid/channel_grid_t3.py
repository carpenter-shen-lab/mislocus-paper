#!/usr/bin/env python3
"""Issue #33: T3 selection-metric table for the fine-tuned SubCell ViT channel grid.

The selection metric is the release loop's own: macro allele AP over the fixed T3 validation cells, every 10
passes; the selected checkpoint is best_model_ap.ckpt (selection.json). Reads the t3_gate.py outputs of the
#33 runs (vs the matching 4ch run on the same classes and cells) and of the #3 2ch held-out run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = [('held-out 3ch ViT', 'subcell_holdout_v1_rbg_vit-t3.json', 'holdout4ch', 'held-out 4ch ViT'),
        ('fine-tuned 2ch ViT (all genes)', 'subcell_finetuned_bg_vit_s42-t3.json', 'released4ch', 'released 4ch ViT s42'),
        ('fine-tuned 3ch ViT (all genes)', 'subcell_finetuned_rbg_vit_s42-t3.json', 'released4ch', 'released 4ch ViT s42')]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checks', type=Path, required=True)
    ap.add_argument('--issue3-checks', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    rows = []
    entries = [(label, a.checks / f, ref, refl) for label, f, ref, refl in RUNS]
    entries.insert(0, ('held-out 2ch ViT (#3)', a.issue3_checks / 'vit-bg-s42-holdout-t3.json', 'holdout4ch', 'held-out 4ch ViT'))
    lines = ['| run | selected pass | T3 macro-AP (selected) | matching 4ch run, same classes and cells | passes 10 / 50 / 100 |',
             '|---|---|---|---|---|']
    for label, path, ref, refl in entries:
        if not path.exists():
            lines.append(f'| {label} | – | – | – | – |')
            continue
        d = json.loads(path.read_text())
        sel, final = d['selection'], d['final']
        bp = d['by_pass']
        traj = ' / '.join(f"{bp[str(p)]['holdout']:.3f}" if str(p) in bp else '–' for p in (10, 50, 100))
        rows.append({'run': label, 'pass': sel['pass'], 'macro_ap': sel['macro_ap'], 'reference': refl,
                     'reference_macro_ap_same_classes': final.get(f'{ref}_retained'), 'classes': d['retained_classes']})
        lines.append(f"| {label} | {sel['pass']} | {sel['macro_ap']:.3f} | {refl}: {final.get(f'{ref}_retained', float('nan')):.3f} "
                     f"({d['retained_classes']} classes) | {traj} |")
    md = '\n'.join(lines) + '\n'
    a.output.write_text(md)
    a.output.with_suffix('.json').write_text(json.dumps(rows, indent=1) + '\n')
    print(md)


if __name__ == '__main__':
    main()
