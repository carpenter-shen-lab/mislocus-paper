"""Rebuttal #3/#33: optional 2-channel (bg) and 3-channel (rbg) fine-tuning keep every released 4-channel identity unchanged."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from prot_loc_benchmark.config import SUBCELL_CHANNEL_FILES
from prot_loc_benchmark.representations.subcell_finetune import MisLocusSubCellDataset
from prot_loc_benchmark.representations.subcell_protocol import (
    CHANNEL_SETS, channel_files, model_config, resolved_protocol, validate_config,
)
from utils.augmentations import RemoveChannel

RELEASED = Path(__import__('os').path.expandvars('${MISLOCUS_WORK}/subcell-training/production-20260923-v2/runs'))
# HPA-pretrained 3-channel (MT/AGP, DNA, protein) SubCell ViT, the frozen 3ch 'portable rbg' setting.
RBG_WEIGHTS = Path(__import__('os').path.expandvars('${SUBCELL_WEIGHTS}/rbg/vit_supcon_model/encoder.pth'))
RBG_SHA256 = '8d1e299f2cfc6675e22cb6504d1703f8871cd9bb73a8e1e885d8c06cdd868812'
# The 2-channel held-out ViT trained in #3 with the bg channel set (its recorded identity must not change).
BG_RUN = Path(__import__('os').path.expandvars('${MISLOCUS_DATA}/models/sc-ft-2ch-vit-heldout/run.json'))


class ChannelSetTest(unittest.TestCase):
    def test_default_identity_is_the_released_one(self):
        for family in ('vit', 'mae'):
            self.assertEqual(resolved_protocol(family), resolved_protocol(family, 'rybg'))
            self.assertEqual(model_config(family), model_config(family, 4))
            run = RELEASED / f'{family}-s42' / 'run.json'
            if run.exists():  # the released identity, recorded at training time
                self.assertEqual(json.loads(json.dumps(resolved_protocol(family))),
                                 json.loads(run.read_text())['resolved'])
        self.assertEqual(channel_files('rybg'), list(SUBCELL_CHANNEL_FILES))

    def test_bg_changes_only_channels_and_patch_embedding(self):
        base, bg = resolved_protocol('vit'), resolved_protocol('vit', 'bg')
        self.assertEqual(bg['channels'], ['dna', 'gfp'])
        self.assertEqual(bg['model']['vit_model']['args']['num_channels'], 2)
        self.assertFalse(bg['remove_channel_active'])
        changed = {k for k in set(base) | set(bg) if base.get(k) != bg.get(k)}
        self.assertEqual(changed, {'model', 'channels', 'channel_set', 'remove_channel_active'})
        self.assertEqual(channel_files('bg'), ['dna.npy', 'gfp.npy'])

    def test_bg_identity_is_the_recorded_one(self):
        self.assertEqual(resolved_protocol('vit', 'bg')['remove_channel_active'], False)
        if BG_RUN.exists():
            self.assertEqual(json.loads(json.dumps(resolved_protocol('vit', 'bg'))),
                             json.loads(BG_RUN.read_text())['resolved'])

    def test_rbg_changes_only_channels_and_patch_embedding(self):
        base, rbg = resolved_protocol('vit'), resolved_protocol('vit', 'rbg')
        self.assertEqual(rbg['channels'], ['agp', 'dna', 'gfp'])
        self.assertEqual(rbg['model']['vit_model']['args']['num_channels'], 3)
        self.assertTrue(rbg['remove_channel_active'])
        changed = {k for k in set(base) | set(rbg) if base.get(k) != rbg.get(k)}
        self.assertEqual(changed, {'model', 'channels', 'channel_set', 'remove_channel_active'})
        model_changes = [(k, base['model']['vit_model']['args'][k], v)
                         for k, v in rbg['model']['vit_model']['args'].items() if base['model']['vit_model']['args'][k] != v]
        self.assertEqual(model_changes, [('num_channels', 4, 3)])
        self.assertEqual({k: v for k, v in rbg['model'].items() if k != 'vit_model'},
                         {k: v for k, v in base['model'].items() if k != 'vit_model'})
        self.assertEqual(channel_files('rbg'), ['agp.npy', 'dna.npy', 'gfp.npy'])
        with self.assertRaises(ValueError):
            model_config('vit', 5)

    def test_rbg_pretrained_weights_load_strictly(self):
        from types import SimpleNamespace
        from models.get_models import get_model_dict
        from prot_loc_benchmark.representations.subcell_training import load_pretrained_weights
        if not RBG_WEIGHTS.exists():
            self.skipTest('HPA-pretrained rbg ViT not available')
        components = get_model_dict(model_config('vit', 3))
        target = SimpleNamespace(encoder=components['vit_model'], pool_model=components['pool_model'])
        load_pretrained_weights(target, RBG_WEIGHTS, RBG_SHA256)
        self.assertEqual(tuple(target.encoder.embeddings.patch_embeddings.projection.weight.shape), (768, 3, 16, 16))

    def test_config_validation(self):
        config = dict(protocol='subcell-allele-rybg-v2', family='vit', seed=42, sampling_seed=42, preflight='p',
                      pretrained_weights='w', pretrained_sha256='s', output='o', workers=2, devices=1,
                      mask_prob=0, return_cell_mask=False, object_mask_ratio=0)
        validate_config(config)
        validate_config({**config, 'channels': 'bg'})
        validate_config({**config, 'channels': 'rbg'})
        with self.assertRaises(ValueError):
            validate_config({**config, 'channels': 'ybg'})
        with self.assertRaises(ValueError):
            validate_config({**config, 'extra': 1})

    def test_remove_channel_is_inactive_for_two_channels(self):
        torch.manual_seed(0)
        x = torch.ones(2, 4, 4)
        for _ in range(50):
            self.assertTrue(torch.equal(RemoveChannel(p=1.)(x.clone()), x))

    def test_remove_channel_blanks_one_context_channel_for_three_channels(self):
        torch.manual_seed(0)
        blanked = set()
        for _ in range(200):
            y = RemoveChannel(p=1.)(torch.ones(3, 4, 4))
            zero = [c for c in range(3) if not y[c].any()]
            self.assertEqual(len(zero), 1)
            blanked.update(zero)
        self.assertEqual(blanked, {0, 1})  # AGP or DNA, never GFP

    def test_dataset_reads_selected_channels_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / 'A'
            base.mkdir()
            for value, name in enumerate(CHANNEL_SETS['rybg'], start=1):
                np.save(base / f'{name}.npy', np.full((2, 128, 128), value, dtype=np.uint16))
            frame = pd.DataFrame({'cell_id': ['B/c0', 'B/c1'], 'Metadata_gene_allele': ['A', 'A'], 'class_index': [0, 0],
                                  'base_path': [str(base)] * 2, 'cell_idx': [0, 1]})
            four = MisLocusSubCellDataset(frame, {'A': 0})[0]['image']
            two = MisLocusSubCellDataset(frame, {'A': 0}, channel_files=channel_files('bg'))[0]['image']
            self.assertEqual(four[:, 0, 0].tolist(), [1, 2, 3, 4])
            self.assertEqual(two[:, 0, 0].tolist(), [3, 4])
            three = MisLocusSubCellDataset(frame, {'A': 0}, channel_files=channel_files('rbg'))[0]['image']
            self.assertEqual(three[:, 0, 0].tolist(), [1, 3, 4])


if __name__ == '__main__':
    unittest.main()
