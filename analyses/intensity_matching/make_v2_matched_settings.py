#!/usr/bin/env python3
"""Issue #35 step 3: protocol v2 settings plus the plan 6b intensity-matching block.

Each output is ``configs/analysis/settings-v2.json`` unchanged (v2 XGB eligibility:
cap 5, 2 of 3 training plates, controls filtered like variants) plus the
``intensity_matching`` block copied verbatim from the pinned plan 6b settings of the
same mode (same matching config, same per-batch intensity tables and hashes).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    base = json.loads((ROOT / 'configs/analysis/settings-v2.json').read_text())
    for mode in ['gfp', 'gfp_size']:
        plan6b = json.loads((ROOT / f'configs/rebuttal_b/settings-plan6b-{mode}.json').read_text())
        assert plan6b['settings'] == base['settings'] and plan6b['batches'] == base['batches']
        settings = {**base, 'issue': [base.get('issue'), 35], 'intensity_matching': plan6b['intensity_matching']}
        path = ROOT / f'configs/rebuttal_p/settings-v2-matched-{mode}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(settings, indent=2) + '\n')
        print(path, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
