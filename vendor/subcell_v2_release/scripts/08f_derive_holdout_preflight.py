#!/usr/bin/env python3
"""Rebuttal #3: derive a held-out-gene v2 preflight from a verified released preflight.

Every cell of the held-out genes (reference and variants; T1/T2 training, T3 validation and
T4) is removed. class_index is rebuilt from the remaining T1/T2 alleles; the fixed T3
validation list is the parent's list restricted to retained alleles. Output must be new.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src')]

from prot_loc_benchmark.representations.subcell_manifest import derive_holdout_preflight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True, help='Released cohort-common-preparer preflight')
    parser.add_argument('--holdout-config', type=Path, required=True, help='configs/rebuttal_a/holdout_genes_v1.json')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    derive_holdout_preflight(args.parent, args.output, args.holdout_config)


if __name__ == '__main__':
    main()
