#!/usr/bin/env python3
"""Issue #3/#33 export gate: a full fine-tuned SubCell export covers the same ordered cells as the released one.

Compares each batch's ordered_cell_ids_sha256 and cell count in EXPORT/extraction.json with the released
ViT s42 export receipt (verified-production-vit.json), and records the selected pass, checkpoint, channel set
and whether a held-out training preflight is bound. Exit code 1 when any check fails.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REFERENCE = Path(__import__('os').path.expandvars('${MISLOCUS_WORK}/subcell-training/jobs/extraction-s42-all-20260923-v1/verified-production-vit.json'))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--channel-set', required=True, choices=['rybg', 'rbg', 'bg'])
    ap.add_argument('--expect-training-preflight', action='store_true')
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    ext = json.loads((a.export / 'extraction.json').read_text())
    ref = json.loads(REFERENCE.read_text())
    batches = {b: {'cells': o['cells'], 'same_ordered_cell_ids': o['ordered_cell_ids_sha256'] == ref['outputs'][b]['ordered_cell_ids_sha256']
                   and o['cells'] == ref['outputs'][b]['cells']} for b, o in ext['outputs'].items()}
    channel_set = ext.get('channel_set', 'rybg')
    result = {'export': str(a.export / 'extraction.json'), 'reference': str(REFERENCE), 'batches': batches,
              'cells_total': sum(v['cells'] for v in batches.values()),
              'training_preflight_bound': 'training_preflight' in ext, 'selected_pass': ext['selected_pass'],
              'checkpoint_sha256': ext['checkpoint_sha256'], 'channel_set': channel_set}
    result['pass'] = bool(set(batches) == set(ref['outputs']) and all(v['same_ordered_cell_ids'] for v in batches.values())
                          and result['cells_total'] == ref['cells'] and channel_set == a.channel_set
                          and result['training_preflight_bound'] == a.expect_training_preflight
                          and ext.get('artifact_kind') == 'raw_embeddings')
    a.output.write_text(json.dumps(result, indent=1) + '\n')
    print(json.dumps(result))
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
