"""Where the paper builders read and write.

The builders were written against the analysis host's run folders (``<work>/runs/issue-N/...``) and the paper checkout
(``<work>/mislocus_preprint/figures/rebuttal_v2``). They now name those places through the legacy roots below, which resolve
onto the released dataset (``MISLOCUS_DATA``) and the build folder (``MISLOCUS_BUILD``):

* ``runs/<issue path>``      -> ``$MISLOCUS_DATA/results/<new path>`` (``LEGACY_DIRS`` and the score rule; LEGACY_NAMES.md)
* ``mislocus_preprint/figures/rebuttal_v2/`` -> ``$MISLOCUS_BUILD/figures/rebuttal_v2/`` (the generated paper items)
* ``runs/issue-28/gb-clinvar.csv`` -> ``$MISLOCUS_BUILD/intermediate/gb-clinvar.csv`` (the one intermediate a builder writes)

A legacy path is resolved when it is used as a file path (``os.fspath``); its text (``str``) stays the original path, so
records and builders that select sources by name are unchanged. Builders keep their own path arithmetic.
Paths that do not resolve raise an error instead of reading anything else.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK_PREFIX = '/analysis/mislocus/'
RUN002_PREFIX = ('/analysis/mislocus-cleanup/agent-handoff-2026-10-27/workspaces/corrected-rerun/'
                 'full-feature-rerun-2026-11-10-002/output/attempt-001/')
RC_PREFIX = '/analysis/mislocus-cleanup/release-candidate-2026-10-27/'
WS_PREFIX = RUN002_PREFIX[:-len('output/attempt-001/')]   # run 002 workspace
WS_REP_DIRS = {
    'cellprofiler': 'cellprofiler',
    'subcell_finetuned_vit': 'sc-ft-vit',
    'subcell_finetuned_mae': 'sc-ft-mae',
    'subcell_portable_rbg_vit': 'sc-frozen-3ch-vit',
    'subcell_portable_rbg_mae': 'sc-frozen-3ch-mae',
    'vit': 'morphem',
    'morphem': 'morphem',
    'cytoself': 'cytoself',
    'dinov3_vits': 'dinov3-vits',
    'dino_vits16': 'dinov3-vits',
}
LEGACY_DIRS = [  # runs/<legacy> -> results/<new>; sub-folders kept
    ('issue-28/reports/', 'reports/'), ('issue-18/reports/v2-001/', 'reports/protocol-v2/'),
    ('issue-33/comparison/all-genes/', 'reports/channel-grid-vit/'), ('issue-37/comparison-mae/all-genes/', 'reports/channel-grid-mae/'),
    ('issue-33/comparison/heldout/', 'reports/heldout/channel-grid-vit/'), ('issue-37/comparison-mae/heldout/', 'reports/heldout/channel-grid-mae/'),
    ('issue-3/comparison-v2-final/', 'reports/heldout/sc-ft-vit/'), ('issue-3/comparison-v2-mae/', 'reports/heldout/sc-ft-mae/'),
    ('issue-3/comparison-v2-bg/', 'reports/heldout/sc-ft-2ch-vit/'), ('issue-3/comparison-v2-cyto-s43/', 'reports/heldout/cytoself/'),
    ('issue-3/comparison-v2-cyto/', 'reports/heldout/cytoself-seed42/'), ('issue-3/harmonized/', 'reports/heldout/harmonized/'),
    ('issue-29/reports/main28/', 'reports/context/'), ('issue-4/plan6b/reports/', 'reports/intensity-matched-v1/'),
    ('issue-36/', 'analyses/fixed-scale/'), ('issue-38/', 'analyses/strict-rule/'), ('issue-7/topk/out/', 'analyses/topk/'),
    ('issue-21/importances/summary-v2/', 'analyses/channel-attribution/importances/'), ('issue-21/v2/main/', 'analyses/channel-attribution/overlap/'),
    ('issue-28/shap-v2/', 'analyses/shap/'), ('issue-20/v2-final-001/', 'analyses/paired-cells/v2-final/'),
    ('issue-39/paired-cells-percell-final/', 'analyses/paired-cells/paper/'), ('issue-39/', 'paper-intermediates/'),
    ('issue-34-manual/colleague/results-3raters/three-raters.md', 'blinded/three-raters.md'),
    ('issue-34-manual/colleague/results-3raters/model-auroc-three-raters.csv', 'blinded/model-auroc-three-raters.csv'),
    ('issue-34-manual/heldout-profile-intersection/', 'blinded/heldout-profile-intersection/'),
]
SCORES = re.compile(r'^(?P<issue>issue-[\w-]+)/(?:[\w-]+/)*?scoring/(?:[\w-]+/)*?(?P<attempt>[\w.-]+)/scores/(?P<rest>.*)$')


def data_root() -> Path:
    p = os.environ.get('MISLOCUS_DATA')
    if not p:
        raise RuntimeError('set MISLOCUS_DATA to the MisLocus dataset folder')
    return Path(p)


def build_root() -> Path:
    return Path(os.environ.get('MISLOCUS_BUILD', ROOT / 'build'))


@lru_cache(None)
def _score_runs() -> dict:
    import yaml
    s = yaml.safe_load((ROOT / 'configs/settings.yaml').read_text())
    out = {}
    for x in s['settings']:
        rep, ch = x['unified_name'].split('/')
        for task, run in x['archive_score_runs'].items():
            out[(task, rep, ch if task != 'hpa' else None, run.rsplit('/', 1)[-1])] = x['setting']
    return out


def _score_path(run: str, rest: str) -> str:
    parts = rest.split('/') if rest else []
    if parts and parts[0] == 'hpa':
        hpa = [s for (t, r, c, rn), s in _score_runs().items() if t == 'hpa' and rn == run and len(parts) > 1 and r == parts[1]]
        return f"scores/hpa/{hpa[0]}/{'/'.join(parts[2:])}" if hpa else f"scores-other/{run}/{rest}"
    if len(parts) >= 3:
        s = _score_runs().get((parts[0], parts[1], parts[2], run))
        if s:
            return f"scores/{parts[0]}/{s}/{'/'.join(parts[3:])}".rstrip('/')
    return f'scores-other/{run}/{rest}'.rstrip('/')


def resolve(legacy: str) -> str:
    """Absolute legacy path -> path in the dataset or the build folder."""
    s = str(legacy)
    if s.startswith(WORK_PREFIX):
        rel = s[len(WORK_PREFIX):]
        if rel.startswith('mislocus_preprint/figures/rebuttal_v2'):
            return str(build_root() / 'figures/rebuttal_v2' / rel[len('mislocus_preprint/figures/rebuttal_v2'):].lstrip('/'))
        if rel == 'runs/issue-5/labels-frozen-2026-11-10-v2/localization_labels.csv':   # expert labels: derive locally (copyright)
            p = os.environ.get('MISLOCUS_EXPERT_LABELS')
            if not p:
                raise RuntimeError('set MISLOCUS_EXPERT_LABELS to localization_labels.csv from labels/expert/derive_expert_labels.py')
            return p
        if rel == 'runs/issue-28/gb-clinvar.csv':
            return str(build_root() / 'intermediate/gb-clinvar.csv')
        if rel.startswith('runs/'):
            r = rel[len('runs/'):]
            m = SCORES.match(r) or SCORES.match(r + '/')
            if m:
                return str(data_root() / 'results' / _score_path(f"{m['issue']}__{m['attempt']}", m['rest'].rstrip('/')))
            for a, b in LEGACY_DIRS:
                if r.startswith(a) or r + '/' == a:
                    return str(data_root() / 'results' / (b + r[len(a):]))
    elif s.startswith(RUN002_PREFIX + 'scores/'):
        rest = s[len(RUN002_PREFIX + 'scores/'):]
        return str(data_root() / 'results' / _score_path('run002', rest))
    elif s.startswith(RUN002_PREFIX + 'pooled/'):
        parts = s[len(RUN002_PREFIX + 'pooled/'):].split('/')
        if len(parts) == 2 and parts[0] in WS_REP_DIRS and parts[1] == 'features.parquet':
            return str(data_root() / 'features' / WS_REP_DIRS[parts[0]] / 'pooled.parquet')
    elif s == WS_PREFIX + 'data/metadata/allele_inventory.parquet':
        return str(data_root() / 'manifest/alleles.parquet')
    elif s.startswith(WS_PREFIX + 'data/representations/'):
        parts = s[len(WS_PREFIX + 'data/representations/'):].split('/')
        if len(parts) == 3 and parts[0] in WS_REP_DIRS and parts[2] == 'features.parquet':
            return str(data_root() / 'features' / WS_REP_DIRS[parts[0]] / f'{parts[1]}.parquet')
    elif s.startswith(RC_PREFIX + 'figures/'):
        return str(data_root() / 'results/paper-intermediates/release-candidate-figures' / s[len(RC_PREFIX + 'figures/'):])
    if os.environ.get('MISLOCUS_WORK') and s.startswith(WORK_PREFIX + 'runs/'):   # analyses: their own work area
        return str(Path(os.environ['MISLOCUS_WORK']) / s[len(WORK_PREFIX):])
    raise FileNotFoundError(f'no released location for {s} (see paper/paths.py)')


class LegacyPath(os.PathLike):
    """A path in the original analysis layout; resolves to the released layout when used as a path."""
    __slots__ = ('legacy',)

    def __init__(self, legacy):
        self.legacy = str(legacy)

    def __fspath__(self):
        return resolve(self.legacy)

    @staticmethod
    def _make(legacy: str):
        # an existing released file becomes a plain Path (libraries such as polars accept only str/Path);
        # folders stay legacy so that sub-paths are mapped as a whole (score folders change layout below them)
        try:
            r = resolve(legacy)
        except (FileNotFoundError, RuntimeError):   # no released location, or MISLOCUS_DATA unset
            return LegacyPath(legacy)
        return Path(r) if os.path.isfile(r) else LegacyPath(legacy)

    def __truediv__(self, other):
        return LegacyPath._make(self.legacy.rstrip('/') + '/' + str(other))

    def __add__(self, other):
        return LegacyPath._make(self.legacy + str(other))

    def __str__(self):   # the text stays the original path (records, and builders that select sources by it);
        return self.legacy   # opening goes through os.fspath, which resolves

    def __repr__(self):
        return f'LegacyPath({self.legacy!r})'

    def __eq__(self, other):
        return isinstance(other, LegacyPath) and other.legacy == self.legacy

    def __hash__(self):
        return hash(self.legacy)

    def __lt__(self, other):   # same order as the original Path objects
        from pathlib import PurePosixPath as P
        return P(self.legacy) < P(other.legacy if isinstance(other, LegacyPath) else other)

    @property
    def name(self):
        return self.legacy.rstrip('/').rsplit('/', 1)[-1]

    @property
    def parent(self):
        return LegacyPath(self.legacy.rstrip('/').rsplit('/', 1)[0])

    def __getattr__(self, attr):   # Path methods (is_file, read_text, glob, iterdir, ...) on the resolved path
        return getattr(Path(self.__fspath__()), attr)


WORK = LegacyPath(WORK_PREFIX)
RUN002 = LegacyPath(RUN002_PREFIX)
RC = LegacyPath(RC_PREFIX)
WS = LegacyPath(WS_PREFIX)
FIG = Path(build_root()) / 'figures/rebuttal_v2'
