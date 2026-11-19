#!/usr/bin/env python3
"""Extract frozen SubCell embeddings (bg / rbg / rybg) after 08a preflight; no training.

Same entry point as the September four-channel job (``08b_extract_subcell_embeddings.py``
-> ``subcell_extract.main(frozen=True)``), plus ``--channels`` (rebuttal #4 plan 3).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'vendor/subcell_embed')]

from prot_loc_benchmark.representations.subcell_extract import main

if __name__ == '__main__':
    main(frozen=True)
