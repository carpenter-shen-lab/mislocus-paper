"""Issue #28: every representation/channel setting of the regenerated paper items.

One row per setting: display name, group (frozen / adapted / trivial baseline), which tasks
have protocol-v2 scores, and where the completed per-batch score directories live. Paths are
absolute on the analysis host; they are recorded (with sha256s) in the issue #28 manifest.
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401

from dataclasses import dataclass, field
from pathlib import Path

RUNS = (WORK + 'runs')
# RUN002: the run 002 output root (paper/paths.py)
V2 = RUNS / 'issue-18/scoring/v2-attempt-001'
I9 = RUNS / 'issue-9/scoring'
I28 = RUNS / 'issue-28/scoring'
PLAN1 = RUNS / 'issue-4/scoring/plan1-attempt-006'
PLAN3_BG = RUNS / 'issue-4/plan3/scoring/plan3-bg-attempt-005'
BATCHES = ['2024_01_23_Batch_7', '2024_02_06_Batch_8', '2025_01_27_Batch_13',
           '2025_01_28_Batch_14', '2025_03_17_Batch_15', '2025_03_17_Batch_16']

GROUPS = {
    'adapted': 'Adapted (trained or fine-tuned on MisLocus images)',
    'frozen': 'Frozen (pretrained or engineered, no MisLocus training)',
    'baseline': 'Trivial baselines',
}


@dataclass(frozen=True)
class Setting:
    representation: str
    channel: str
    name: str
    group: str
    xgb: Path | None = None  # root containing xgb/<rep>/<channel>/<batch>
    pa: Path | None = None   # root containing pa/<rep>/<channel>/<batch>
    hpa: Path | None = None  # directory with the HPA evaluation of this representation
    original: bool = False   # one of the nine settings of the paper
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def key(self) -> tuple[str, str]:
        return self.representation, self.channel

    def score_dir(self, task: str, batch: str) -> Path:
        root = {'xgb': self.xgb, 'pa': self.pa}[task]
        if root is None:
            raise KeyError(f'{self.key} has no {task} scores')
        return root / task / self.representation / self.channel / batch


def _orig(rep, ch, name, group):
    return Setting(rep, ch, name, group, xgb=V2 / 'scores', pa=RUN002 / 'scores',
                   hpa=RUN002 / 'scores/hpa' / rep, original=True)


ALL_SETTINGS: list[Setting] = [
    # Adapted to MisLocus images.
    _orig('subcell_finetuned_vit', 'EMBED', 'SC ft/ViT', 'adapted'),
    _orig('subcell_finetuned_mae', 'EMBED', 'SC ft/MAE', 'adapted'),
    _orig('cytoself', 'combined', 'Cytoself', 'adapted'),
    # Frozen pretrained (or engineered) features.
    Setting('subcell_frozen_rybg_vit', 'EMBED', 'SC frozen 4ch/ViT', 'frozen',
            xgb=RUNS / 'issue-3/scoring/frozen4ch-attempt-001/scores', pa=PLAN1 / 'scores', hpa=PLAN1 / 'scores/hpa/subcell_frozen_rybg_vit'),
    Setting('subcell_frozen_rybg_mae', 'EMBED', 'SC frozen 4ch/MAE', 'frozen',
            xgb=I28 / 'frozen4ch-mae-attempt-001/scores', pa=PLAN1 / 'scores', hpa=PLAN1 / 'scores/hpa/subcell_frozen_rybg_mae'),
    _orig('subcell_portable_rbg_mae', 'EMBED', 'SC frozen 3ch/MAE', 'frozen'),
    _orig('subcell_portable_rbg_vit', 'EMBED', 'SC frozen 3ch/ViT', 'frozen'),
    Setting('subcell_frozen_bg_vit', 'EMBED', 'SC frozen 2ch/ViT', 'frozen',
            xgb=I28 / 'frozen2ch-vit-attempt-001/scores', pa=PLAN3_BG / 'scores', hpa=PLAN3_BG / 'scores/hpa/subcell_frozen_bg_vit'),
    Setting('subcell_frozen_bg_mae', 'EMBED', 'SC frozen 2ch/MAE', 'frozen',
            xgb=I28 / 'frozen2ch-mae-attempt-001/scores', pa=PLAN3_BG / 'scores', hpa=PLAN3_BG / 'scores/hpa/subcell_frozen_bg_mae'),
    _orig('vit', 'ALL', 'MorphEM ALL', 'frozen'),
    _orig('vit', 'GFP', 'MorphEM GFP', 'frozen'),
    Setting('dino_vits16', 'ALL', 'DINOv3 ViT-S ALL', 'frozen', xgb=I9 / 'dino-attempt-001/scores', pa=I9 / 'dino-attempt-001/scores',
            hpa=I9 / 'dino-attempt-001/scores/hpa/dino_vits16'),
    Setting('dino_vits16', 'GFP', 'DINOv3 ViT-S GFP', 'frozen', xgb=I9 / 'dino-attempt-001/scores', pa=I9 / 'dino-attempt-001/scores',
            hpa=I9 / 'dino-attempt-001/scores/hpa/dino_vits16'),
    Setting('dino_vitb16', 'ALL', 'DINOv3 ViT-B ALL', 'frozen', xgb=I9 / 'dino_b-attempt-001/scores', pa=I9 / 'dino_b-attempt-001/scores',
            hpa=I9 / 'dino_b-attempt-001/scores/hpa/dino_vitb16'),
    Setting('dino_vitb16', 'GFP', 'DINOv3 ViT-B GFP', 'frozen', xgb=I9 / 'dino_b-attempt-001/scores', pa=I9 / 'dino_b-attempt-001/scores',
            hpa=I9 / 'dino_b-attempt-001/scores/hpa/dino_vitb16'),
    _orig('cellprofiler', 'ALL', 'CellProfiler ALL', 'frozen'),
    _orig('cellprofiler', 'GFP', 'CellProfiler GFP', 'frozen'),
    # Trivial baselines (#9).
    Setting('intensity_only', 'GFP', 'Intensity GFP', 'baseline', xgb=I9 / 'baselines-attempt-001/scores',
            pa=I9 / 'baselines-attempt-001/scores', notes=('PA/HPA cosine on one feature is degenerate (sign only); not shown',)),
    Setting('intensity_only', 'ALL', 'Intensity ALL', 'baseline', xgb=I9 / 'baselines-attempt-001/scores',
            pa=I9 / 'baselines-attempt-001/scores', hpa=I9 / 'baselines-attempt-001/scores/hpa/intensity_only'),
    Setting('intensity_only', 'Morph', 'Morphology-only', 'baseline', xgb=I9 / 'baselines-attempt-001/scores',
            pa=I9 / 'baselines-attempt-001/scores', hpa=I9 / 'baselines-attempt-001/scores/hpa/intensity_only'),
    Setting('cell_count', 'SITE', 'Cell count (site)', 'baseline', xgb=I9 / 'baselines-attempt-001/scores'),
    Setting('cell_count_abundance', 'WELL', 'Cell count (well)', 'baseline', xgb=I9 / 'abundance-002/scores'),
]

# Settings scored but left out of the paper. This is the single switch for the paper's setting family: every table,
# figure, BH family, bootstrap and cross-setting statistic built from SETTINGS (or from EXCLUDED_SETTINGS / EXCLUDED_NAMES
# for generators that read report rows directly) leaves them out. 2026-11-18, user decision: DINOv3 ViT-B (ALL and GFP, and
# its context-only row) removed from the paper, DINOv3 ViT-S kept (19 image settings, five families; #28 calibration set 15).
# 2026-11-18 (later, user decision via e2): the well-level cell-count baseline (cell_count_abundance / WELL) is out as well; the
# site-level count stays (four trivial baselines).
EXCLUDED_SETTINGS: frozenset = frozenset({('dino_vitb16', 'ALL'), ('dino_vitb16', 'GFP'), ('cell_count_abundance', 'WELL')})
EXCLUDED_REPRESENTATIONS: frozenset = frozenset({'dino_vitb16'})   # also its context-only features (Table 12)
SETTINGS: list[Setting] = [s for s in ALL_SETTINGS if s.key not in EXCLUDED_SETTINGS]
EXCLUDED_NAMES: frozenset = frozenset(s.name for s in ALL_SETTINGS if s.key in EXCLUDED_SETTINGS)


def excluded(representation: str, channel: str | None = None, name: str | None = None) -> bool:
    """True for a setting (by key, representation or display name) that the paper leaves out."""
    if name is not None and name.replace('\\&', '&') in EXCLUDED_NAMES:
        return True
    return representation in EXCLUDED_REPRESENTATIONS or (representation, channel) in EXCLUDED_SETTINGS

# PA/HPA values that are computed but not interpretable (single-feature cosine).
DEGENERATE_PA = {('intensity_only', 'GFP')}

BY_KEY = {s.key: s for s in ALL_SETTINGS}   # lookups also resolve excluded settings
ORIGINAL = [s for s in SETTINGS if s.original]
# Paper order of the nine original settings (release-candidate tables and figures).
PAPER_ORDER = [('subcell_finetuned_vit', 'EMBED'), ('subcell_finetuned_mae', 'EMBED'), ('subcell_portable_rbg_mae', 'EMBED'),
               ('subcell_portable_rbg_vit', 'EMBED'), ('vit', 'ALL'), ('vit', 'GFP'), ('cytoself', 'combined'),
               ('cellprofiler', 'ALL'), ('cellprofiler', 'GFP')]
# Paper display names of the release candidate, for the before/after index.
PAPER_NAMES = {('subcell_finetuned_vit', 'EMBED'): 'SC ft/ViT', ('subcell_finetuned_mae', 'EMBED'): 'SC ft/MAE',
               ('subcell_portable_rbg_mae', 'EMBED'): 'SC rbg/MAE', ('subcell_portable_rbg_vit', 'EMBED'): 'SC rbg/ViT',
               ('vit', 'ALL'): 'MorphEM ALL', ('vit', 'GFP'): 'MorphEM GFP', ('cytoself', 'combined'): 'Cytoself',
               ('cellprofiler', 'ALL'): 'CellProfiler ALL', ('cellprofiler', 'GFP'): 'CellProfiler GFP'}


def task_settings(task: str) -> list[Setting]:
    """Settings with completed scores for one task, in table order."""
    return [s for s in SETTINGS if (s.xgb if task == 'xgb' else s.pa) is not None]


def hpa_settings() -> list[Setting]:
    return [s for s in SETTINGS if s.hpa is not None and s.key not in DEGENERATE_PA]
