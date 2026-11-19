"""Issue #7 part 2: HPA localization re-tabulation with gene-bootstrap CIs and paired tests.

Inputs are existing HPA outputs (read-only): run 002 for the 9 paper settings, issue-4 plan 1/3
for the frozen SubCell matched-channel settings and plan 2 for CellProfiler intensity ablations.
HPA scoring is unchanged by protocol v2 (settings-v2.json reuse.hpa = run 002).

Per setting:
  n_display      locations with >=3 measured genes (display family)
  n_sig          display locations with BH q < 0.05 (BH over all 27 returned, as in the paper)
  mean_display   mean over display locations of max(0, location normalized mAP) (paper metric)
  ci             gene bootstrap (resample the 178 reference genes with replacement; a gene's
                 queries enter with its multiplicity; per-location mean normalized AP, floored at 0,
                 averaged over display locations present in the draw) 2000 draws, seed 0
Pairwise (same draws, paired):
  delta, 95% CI, two-sided bootstrap p (2*min(P(d<=0),P(d>=0)));
  Wilcoxon signed-rank on per-gene mean normalized AP over display-location queries.
  Holm across all pairs within each test family.
"""
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host (paper/paths.py); set MISLOCUS_DATA and
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / 'paper'))  # MISLOCUS_WORK (outputs and unreleased inputs)
from paths import WORK, RUN002, WS  # noqa: E402,F401
import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
import polars as pl
from scipy.stats import wilcoxon

R002 = (RUN002 + 'scores/hpa')
I4 = (WORK + 'runs/issue-4')
OUT = Path(sys.argv[1])
N_BOOT, SEED = 2000, 0

SETTINGS = [  # key, label, dir, channel, group
    ('subcell_finetuned_vit/EMBED', 'SubCell ViT fine-tuned (4ch)', R002 / 'subcell_finetuned_vit', 'EMBED', 'paper'),
    ('subcell_finetuned_mae/EMBED', 'SubCell MAE fine-tuned (4ch)', R002 / 'subcell_finetuned_mae', 'EMBED', 'paper'),
    ('subcell_portable_rbg_vit/EMBED', 'SubCell ViT frozen (3ch, released)', R002 / 'subcell_portable_rbg_vit', 'EMBED', 'paper'),
    ('subcell_portable_rbg_mae/EMBED', 'SubCell MAE frozen (3ch, released)', R002 / 'subcell_portable_rbg_mae', 'EMBED', 'paper'),
    ('vit/ALL', 'MorphEm ALL', R002 / 'vit', 'ALL', 'paper'),
    ('vit/GFP', 'MorphEm GFP', R002 / 'vit', 'GFP', 'paper'),
    ('cytoself/combined', 'Cytoself', R002 / 'cytoself', 'combined', 'paper'),
    ('cellprofiler/ALL', 'CellProfiler ALL', R002 / 'cellprofiler', 'ALL', 'paper'),
    ('cellprofiler/GFP', 'CellProfiler GFP', R002 / 'cellprofiler', 'GFP', 'paper'),
    ('subcell_frozen_rybg_vit/EMBED', 'SubCell ViT frozen (4ch)', I4 / 'scoring/plan1-attempt-006/scores/hpa/subcell_frozen_rybg_vit', 'EMBED', 'issue-4'),
    ('subcell_frozen_rybg_mae/EMBED', 'SubCell MAE frozen (4ch)', I4 / 'scoring/plan1-attempt-006/scores/hpa/subcell_frozen_rybg_mae', 'EMBED', 'issue-4'),
    ('subcell_frozen_bg_vit/EMBED', 'SubCell ViT frozen (2ch DNA,GFP)', I4 / 'plan3/scoring/plan3-bg-attempt-005/scores/hpa/subcell_frozen_bg_vit', 'EMBED', 'issue-4'),
    ('subcell_frozen_bg_mae/EMBED', 'SubCell MAE frozen (2ch DNA,GFP)', I4 / 'plan3/scoring/plan3-bg-attempt-005/scores/hpa/subcell_frozen_bg_mae', 'EMBED', 'issue-4'),
    ('cellprofiler_nointensity/ALL', 'CellProfiler ALL, no intensity', I4 / 'scoring/plan2-attempt-006/scores/hpa/cellprofiler_nointensity', 'ALL', 'issue-4'),
    ('cellprofiler_nointensity/GFP', 'CellProfiler GFP, no intensity', I4 / 'scoring/plan2-attempt-006/scores/hpa/cellprofiler_nointensity', 'GFP', 'issue-4'),
]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    disp, qap, inputs = {}, {}, {}
    for key, label, d, ch, grp in SETTINGS:
        dc = pl.read_csv(d / 'display.csv').filter(pl.col('channel') == ch)
        q = pl.read_parquet(d / f'{ch}-query-ap.parquet')
        disp[key], qap[key] = dc, q
        inputs[str(d / 'display.csv')] = sha(d / 'display.csv')
        inputs[str(d / f'{ch}-query-ap.parquet')] = sha(d / f'{ch}-query-ap.parquet')
    # common query index (gene, location); all settings must share it for pairing
    ref = qap[SETTINGS[0][0]].select('Metadata_symbol', 'Metadata_hpa_locations').sort('Metadata_symbol', 'Metadata_hpa_locations')
    display_locs = sorted(disp[SETTINGS[0][0]]['hpa_location'].to_list())
    for key in disp:
        assert sorted(disp[key]['hpa_location'].to_list()) == display_locs, key
        assert qap[key].select('Metadata_symbol', 'Metadata_hpa_locations').sort('Metadata_symbol', 'Metadata_hpa_locations').equals(ref), key
    ref = ref.filter(pl.col('Metadata_hpa_locations').is_in(display_locs))
    genes = sorted(ref['Metadata_symbol'].unique().to_list())
    g_idx = np.array([genes.index(g) for g in ref['Metadata_symbol']])
    l_idx = np.array([display_locs.index(l) for l in ref['Metadata_hpa_locations']])
    nG, nL = len(genes), len(display_locs)
    ap = {}
    for key in qap:
        m = ref.join(qap[key], on=['Metadata_symbol', 'Metadata_hpa_locations'], how='left')
        ap[key] = m['normalized_average_precision'].to_numpy()
    # check point estimate reproduces display.csv
    rng = np.random.default_rng(SEED)
    W = rng.multinomial(nG, np.full(nG, 1 / nG), size=N_BOOT).astype(float)  # (B, nG)
    Wq = W[:, g_idx]  # (B, nQ)
    L = np.zeros((len(ref), nL)); L[np.arange(len(ref)), l_idx] = 1
    den = Wq @ L  # (B, nL)

    def score(apv, weights_q, den_):
        num = (weights_q * apv) @ L
        with np.errstate(invalid='ignore', divide='ignore'):
            loc = num / den_
        loc = np.clip(loc, 0, None)
        return np.nanmean(loc, axis=-1)

    rows, boot = [], {}
    for key, label, d, ch, grp in SETTINGS:
        dc = disp[key]
        point = score(ap[key][None], np.ones((1, len(ref))), np.ones((1, len(ref))) @ L)[0]
        assert abs(point - dc['display_mAP_hpa_norm'].mean()) < 1e-9, (key, point, dc['display_mAP_hpa_norm'].mean())
        b = score(ap[key][None], Wq, den)
        boot[key] = b
        sig = dc.filter(pl.col('below_corrected_p_hpa'))
        rows.append(dict(setting=key, label=label, source=grp, n_display=dc.height, n_sig=sig.height,
                         mean_display=point, ci_lo=float(np.quantile(b, .025)), ci_hi=float(np.quantile(b, .975)),
                         mean_signed=float(dc['mAP_hpa_norm'].mean()),
                         sig_locations='; '.join(sorted(s.split('_')[0] for s in sig['hpa_location']))))
    table = pl.DataFrame(rows).sort('mean_display', descending=True)
    table.write_csv(OUT / 'hpa-table.csv')
    # gene-level means for Wilcoxon
    gm = {}
    for key in ap:
        df = pl.DataFrame({'g': g_idx, 'ap': ap[key]}).group_by('g').agg(pl.col('ap').mean()).sort('g')
        gm[key] = df['ap'].to_numpy()
    prow = []
    keys = [s[0] for s in SETTINGS]
    for a, b in itertools.combinations(keys, 2):
        dlt = boot[a] - boot[b]
        pt = rows[keys.index(a)]['mean_display'] - rows[keys.index(b)]['mean_display']
        pb = min(1.0, 2 * min(((dlt <= 0).sum() + 1) / (N_BOOT + 1), ((dlt >= 0).sum() + 1) / (N_BOOT + 1)))
        w = wilcoxon(gm[a], gm[b])
        prow.append(dict(a=a, b=b, delta=pt, ci_lo=float(np.quantile(dlt, .025)), ci_hi=float(np.quantile(dlt, .975)),
                         p_boot=pb, gene_mean_diff=float((gm[a] - gm[b]).mean()), p_wilcoxon=float(w.pvalue),
                         family='paper' if a in keys[:9] and b in keys[:9] else 'extended'))
    pw = pl.DataFrame(prow)

    def holm(p):
        p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
        for i, j in enumerate(o):
            run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
        return adj
    parts = []
    for fam in ['paper', 'extended']:
        sub = pw.filter(pl.col('family') == fam)
        parts.append(sub.with_columns(pl.Series('p_boot_holm', holm(sub['p_boot'].to_numpy())),
                                      pl.Series('p_wilcoxon_holm', holm(sub['p_wilcoxon'].to_numpy()))))
    pw = pl.concat(parts)
    pw.write_csv(OUT / 'hpa-pairwise.csv')
    json.dump(dict(n_boot=N_BOOT, seed=SEED, genes=nG, display_locations=nL, display_queries=len(ref),
                   inputs_sha256=inputs, script_sha256=sha(__file__)), open(OUT / 'hpa-manifest.json', 'w'), indent=1)
    with pl.Config(tbl_rows=200, tbl_cols=20, fmt_str_lengths=60, tbl_width_chars=250):
        print(table.drop('sig_locations'))
        key_pairs = pw.filter(pl.col('a').is_in(['subcell_finetuned_vit/EMBED', 'cellprofiler/GFP']) | pl.col('b').is_in(['cellprofiler/GFP']))
        print(key_pairs.filter(pl.col('family') == 'paper').select('a', 'b', 'delta', 'ci_lo', 'ci_hi', 'p_boot', 'p_boot_holm', 'gene_mean_diff', 'p_wilcoxon', 'p_wilcoxon_holm'))


if __name__ == '__main__':
    main()
