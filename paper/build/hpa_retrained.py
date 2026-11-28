"""HPA retrieval (21 display locations, gene bootstrap, as setting_table.py) of the models retrained without the
held-out genes, for the held-out HPA table (issue #33 ViT 3ch as a check, #37 MAE 2ch/3ch, #39 Cytoself seed 43 with the
released Cytoself (seed 43) and the earlier seed-42 retraining as checks). Usage: hpa_retrained.py OUT.csv [--cytoself]"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'analyses/heldout_genes'))
from setting_table import hpa_frame  # noqa: E402
N = WORK + 'runs/issue-33/scoring/'
SRC = [('retrained 3ch ViT', N + 'holdout-rbg-attempt-001/scores/hpa/subcell_holdout_v1_rbg_vit', 'EMBED'),
       ('retrained 3ch MAE', N + 'holdout-mae-rbg-attempt-001/scores/hpa/subcell_holdout_v1_rbg_mae', 'EMBED'),
       ('retrained 2ch MAE', N + 'holdout-mae-bg-attempt-001/scores/hpa/subcell_holdout_v1_bg_mae', 'EMBED')]
C = WORK + 'runs/issue-3/scoring/'
D = RUN002 + 'scores/hpa/cytoself'
CYTO = [('released Cytoself (seed 43)', D, 'combined'),
        ('retrained Cytoself (seed 43)', C + 'cyto-holdout-s43-attempt-001/scores/hpa/cytoself_holdout_v1_s43', 'combined'),
        ('retrained Cytoself (seed 42, check)', C + 'cyto-holdout-s42-attempt-001/scores/hpa/cytoself_holdout_v1_s42', 'combined')]
t = hpa_frame(CYTO if '--cytoself' in sys.argv else SRC)
t.to_csv(sys.argv[1], index=False)
print(t.drop(columns='significant_locations').to_string())
