#!/usr/bin/env python3
"""Issue #3 task 1: how much MisLocus data each setting saw (exposure_table.csv).

Facts are transcribed from the training receipts named in `source`; nothing is estimated
except where a cell says so. All settings share the downstream profile normalization of
06_preprocess_profiles.py (released_cleaned), applied after feature extraction.
"""
import argparse
import csv
from pathlib import Path

SUBCELL = __import__('os').path.expandvars('${MISLOCUS_WORK}/subcell-training')   # SubCell training repo checkout (cf70fbae) with its job folders
CYTO = __import__('os').path.expandvars('${MISLOCUS_WORK}/models/cytoself/gfp_nucdist_128_b7b8b13b16_siteqc_s4{2,3,4}/run_summary.json')
PROFILE_DEEP = ('06 deep route, per plate: drop wells <20 cells; RobustMAD vs all cells of the plate; '
                'drop zero-std; clip +-100; Pearson 0.9 decorrelation')
PROFILE_CP = ('06 CellProfiler route, per plate: cell QC; drop wells <20 cells; variant-feature selection; '
              'RobustMAD; clip; blocklists; variance threshold; GFP-aware decorrelation')
FT_DRAWS = '1,241,600 cell draws x 2 views (100 passes x 97 updates x 128 cells) from 1,661,362 T1/T2 cells'
FT_SUP = ('allele identity: 1,562 canonical classes (references + variants of every scored gene); '
          'allele SupCon (weight {w}) + detached CE probe{extra}')
FT_SEL = 'T3 fixed 49,922 cells (32/allele); macro-AP of allele classification every 10 passes; pass 100 selected'

ROWS = [
    # setting, rep, channel, group, pretraining, images seen, supervision, train plates, selection, channels, image norm, profile norm, scored alleles seen, source
    ('SubCell fine-tuned ViT', 'subcell_finetuned_vit', 'EMBED', 'MisLocus-adapted',
     'SubCell ViT-ProtS-Pool on HPA IF (rybg, vit_supcon_model, sha 6a2d117b)', FT_DRAWS,
     FT_SUP.format(w=1, extra=''), 'T1+T2, all 6 batches', FT_SEL,
     'AGP->R, Mito->Y, DNA->B, GFP->G (4ch)', 'x7.47 upsample, centre crop 448, joint per-cell min-max (eps 1e-6)',
     PROFILE_DEEP, 'all (T1/T2 cells of every scored allele and its reference)',
     f'{SUBCELL}/production-20260923-v2/runs/vit-s42/{{run,selection,optimizer}}.json'),
    ('SubCell fine-tuned MAE', 'subcell_finetuned_mae', 'EMBED', 'MisLocus-adapted',
     'SubCell MAE-CellS-ProtS-Pool on HPA IF (rybg, mae_contrast_supcon_model, sha 493ff6d1)', FT_DRAWS,
     FT_SUP.format(w=0.1, extra='; plus MAE reconstruction and cell contrastive (weight 1)'),
     'T1+T2, all 6 batches', FT_SEL.replace('pass 100', 'pass 100 (macro-AP 0.110)'),
     'AGP->R, Mito->Y, DNA->B, GFP->G (4ch)', 'x7.47 upsample, centre crop 448, joint per-cell min-max (eps 1e-6)',
     PROFILE_DEEP, 'all', f'{SUBCELL}/production-20260923-v2/runs/mae-s42/{{run,selection,optimizer}}.json'),
    ('Cytoself', 'cytoself', 'combined', 'MisLocus-adapted',
     'none (trained from scratch on MisLocus)',
     'up to 20 epochs x 1,661,362 T1/T2 cells, batch 64 (archived checkpoints model_8/model_9.pt; exact epoch count of the released seed not recorded)',
     'allele identity: 1,563-class classification head on VQ vectors + VQ-VAE reconstruction',
     'T1+T2, all 6 batches (B7+B8+B13-B16)', 'T3 validation (CytoselfFullTrainer early stopping, patience 6)',
     'GFP + DNA + nuclear distance transform (3ch, 128x128)', 'per-channel intensity scaling (nucdist x0.01)',
     PROFILE_DEEP, 'all', CYTO),
    ('SubCell frozen RBG ViT', 'subcell_portable_rbg_vit', 'EMBED', 'frozen',
     'SubCell ViT-ProtS-Pool on HPA IF (rbg weights)', '0', 'none from MisLocus', 'none', 'none',
     'AGP->R, DNA->B, GFP->G (3ch)', 'x7.47 upsample, centre crop 448, joint per-cell min-max (eps 1e-6)', PROFILE_DEEP, 'none',
     'docs/dataset_bundle.md; HF README representations table'),
    ('SubCell frozen RBG MAE', 'subcell_portable_rbg_mae', 'EMBED', 'frozen',
     'SubCell MAE-CellS-ProtS-Pool on HPA IF (rbg weights)', '0', 'none from MisLocus', 'none', 'none',
     'AGP->R, DNA->B, GFP->G (3ch)', 'x7.47 upsample, centre crop 448, joint per-cell min-max (eps 1e-6)', PROFILE_DEEP, 'none',
     'docs/dataset_bundle.md; HF README representations table'),
    ('MorphEm ALL', 'vit', 'ALL', 'frozen',
     'MorphEm ViT-S/16, DINO on CHAMMI-75 (2.8M images)', '0', 'none from MisLocus', 'none', 'none',
     'each of DNA, Mito, AGP, GFP embedded separately (4 x 384)', 'MorphEm model-card preprocessing per channel, 224x224',
     PROFILE_DEEP, 'none', 'src/prot_loc_benchmark/representations/vit.py'),
    ('MorphEm GFP', 'vit', 'GFP', 'frozen',
     'MorphEm ViT-S/16, DINO on CHAMMI-75 (2.8M images)', '0', 'none from MisLocus', 'none', 'none',
     'GFP only (384)', 'MorphEm model-card preprocessing, 224x224', PROFILE_DEEP, 'none',
     'src/prot_loc_benchmark/representations/vit.py'),
    ('CellProfiler ALL', 'cellprofiler', 'ALL', 'frozen (no learned parameters)',
     'none (hand-crafted features)', '0', 'none', 'none', 'none', 'DNA, Mito, AGP, GFP', 'none',
     PROFILE_CP, 'none', 'pipeline/06_preprocess_profiles.py'),
    ('CellProfiler GFP', 'cellprofiler', 'GFP', 'frozen (no learned parameters)',
     'none (hand-crafted features)', '0', 'none', 'none', 'none', 'GFP features only', 'none',
     PROFILE_CP, 'none', 'pipeline/06_preprocess_profiles.py'),
    # Rebuttal settings (#3 and #4), not among the 9 released settings.
    ('SubCell fine-tuned ViT, held-out genes (rebuttal #3)', 'subcell_holdout_v1_vit', 'EMBED', 'MisLocus-adapted (held-out genes unseen)',
     'as subcell_finetuned_vit', '1,075,200 cell draws x 2 views (100 passes x 84 updates x 128 cells) from 1,444,067 T1/T2 cells',
     'allele identity: 1,358 classes (the 1,562 minus every allele of the 24 held-out genes)',
     'T1+T2 of retained genes only', 'the released T3 list restricted to retained alleles (43,394 cells)',
     'as subcell_finetuned_vit', 'as subcell_finetuned_vit', PROFILE_DEEP,
     'all alleles of the 96 training genes; none of the 24 held-out genes',
     'configs/rebuttal_a/{holdout_genes_v1.json,subcell_vit_s42_holdout_v1.yaml}'),
    ('SubCell frozen RYBG ViT (rebuttal #4)', 'subcell_frozen_rybg_vit', 'EMBED', 'frozen',
     'as subcell_finetuned_vit before fine-tuning (rybg vit_supcon_model)', '0', 'none from MisLocus', 'none', 'none',
     'AGP->R, Mito->Y, DNA->B, GFP->G (4ch)', 'same v2 extractor and image pipeline as the fine-tuned models',
     PROFILE_DEEP, 'none', 'PR #12 (rebuttal/b-input-controls)'),
]
HEADER = ['setting', 'representation', 'channel', 'group', 'pretraining_corpus', 'mislocus_images_seen_in_training',
          'mislocus_supervision', 'mislocus_training_plates', 'mislocus_selection_data', 'input_channels',
          'image_normalization', 'profile_normalization', 'scored_alleles_seen_in_training', 'source']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        writer.writerows(ROWS)


if __name__ == '__main__':
    main()
