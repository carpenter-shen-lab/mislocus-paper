"""Offline checks for the public data layout and the default paper protocol."""

import fnmatch
import json
from pathlib import Path
import runpy
import subprocess
import sys

from prot_loc_benchmark import config
from prot_loc_benchmark.workflows.reproduce import ROOT


def test_paper_download_defaults_and_subsets(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path)
    download = runpy.run_path(str(ROOT / 'pipeline/00_download_dataset.py'))
    resolve = download['_resolve_revision']
    manifest = json.loads((ROOT / 'configs/analysis/inputs.json').read_text())
    settings = json.loads((ROOT / 'configs/analysis/settings-v2.json').read_text())
    settings_v1 = json.loads((ROOT / 'configs/analysis/settings.json').read_text())
    repo = manifest['repository']
    assert resolve(repo, None) == manifest['revision'] == settings['dataset_revision'] == settings_v1['dataset_revision']
    assert resolve(repo, 'main') == 'main'
    assert resolve('other/dataset', None) is None
    batch = settings['batches'][0]
    for reps in (None, ['morphem']):
        patterns = download['_build_allow_patterns'](reps, [batch], False)
        for name in ('README.md', 'LICENSE', 'PROVENANCE.tsv', 'features/settings.yaml'):
            assert any(fnmatch.fnmatchcase(name, p) for p in patterns)
        assert any(fnmatch.fnmatchcase(f'features/morphem/{batch}.parquet', p) for p in patterns)
        assert not any(fnmatch.fnmatchcase(f'features/morphem/{settings["batches"][1]}.parquet', p)
                       for p in patterns)
    for name in ('README.md', 'LICENSE', 'PROVENANCE.tsv'):
        (tmp_path / name).touch()
    download['_cleanup_hf_root_noise']()
    assert len(list(tmp_path.iterdir())) == 3


def test_default_launcher_is_v2(tmp_path):
    command = [sys.executable, str(ROOT / 'pipeline/23_run_analysis.py'), 'plan',
               '--data-root', str(tmp_path), '--output', str(tmp_path / 'out')]
    implicit = subprocess.check_output(command)
    explicit = subprocess.check_output(command + ['--settings', str(ROOT / 'configs/analysis/settings-v2.json')])
    assert json.loads(implicit) == json.loads(explicit)
    assert b'at_least_two_of_three' in implicit and b'sidak' in implicit


def test_external_annotation_paths(tmp_path, monkeypatch):
    monkeypatch.delenv('MISLOCUS_VARIANT_ANNOTATIONS', raising=False)
    monkeypatch.delenv('MISLOCUS_DATA', raising=False)
    monkeypatch.setattr(config, 'DATA_DIR', tmp_path / 'pipeline')
    monkeypatch.setattr(Path, 'home', staticmethod(lambda: tmp_path))
    relative = Path('labels/variant_annotations.parquet')
    assert config.allele_collection_path() == tmp_path / '.cache/mislocus/data' / relative
    (config.DATA_DIR / relative).parent.mkdir(parents=True)
    (config.DATA_DIR / relative).touch()
    assert config.allele_collection_path() == config.DATA_DIR / relative
    monkeypatch.setenv('MISLOCUS_DATA', str(tmp_path / 'dataset'))
    assert config.allele_collection_path() == tmp_path / 'dataset' / relative
    monkeypatch.setenv('MISLOCUS_VARIANT_ANNOTATIONS', str(tmp_path / 'private.parquet'))
    assert config.allele_collection_path() == tmp_path / 'private.parquet'
