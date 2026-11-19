#!/usr/bin/env python3
"""Record the package lists of the environments that produced the rebuttal outputs (issue #39).

Writes into evidence/repro/environments/:
  * <name>-conda.txt   conda packages (name version build channel) from conda-meta;
  * <name>-pip.txt     installed Python distributions (importlib.metadata);
  * comparison.md      each recorded env against the matching environment of this repo's pixi.lock.
Envs: the locked default/gpu envs of this checkout, the SubCell env (runs/issue-3/tools/subcell-env ->
user-b's pixi "subcell" env of SubCell-training commit cf70fbae) used for SubCell training and extraction.
Usage: python tools/record_envs.py
"""
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'evidence/repro/environments'
ENVS = {
    'default': ROOT / '.pixi/envs/default',
    'subcell': ROOT / '.pixi/envs/subcell',   # the SubCell training env of the runs had the same lock builds
    'cytoself': ROOT / '.pixi/envs/cytoself',
    'gpu': ROOT / '.pixi/envs/gpu',  # same lock build as the env the GPU XGB runs used (REPRODUCE.md, Environments)
}


def conda(env: Path):
    out = []
    for f in sorted((env / 'conda-meta').glob('*.json')):
        d = json.loads(f.read_text())
        out.append((d['name'], d['version'], d.get('build', ''), d.get('channel', '')))
    return out


def pip(env: Path):
    code = ('import importlib.metadata as m\n'
            'for d in sorted(m.distributions(), key=lambda d: d.metadata["Name"].lower()):\n'
            '    print(f"{d.metadata[\'Name\']}=={d.version}")')
    r = subprocess.run([str(env / 'bin/python'), '-I', '-c', code], capture_output=True, text=True)
    return r.stdout.strip().split('\n') if r.returncode == 0 else ['(metadata not available: ' + r.stderr.strip()[:200] + ')']


def locked(envname):
    lock = yaml.safe_load((ROOT / 'pixi.lock').read_text())
    pk = lock['environments'][envname]['packages']['linux-64']
    names = {}
    for p in pk:
        url = p.get('conda') or p.get('pypi')
        fn = url.rsplit('/', 1)[-1]
        names[fn] = url
    return names


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ['# Environments of the rebuttal runs', '']
    for name, env in ENVS.items():
        real = env.resolve()
        c, p = conda(real), pip(real)
        (OUT / f'{name}-conda.txt').write_text(f'# {real}\n' + '\n'.join(' '.join(x) for x in c) + '\n')
        (OUT / f'{name}-python-dists.txt').write_text(f'# {real}/bin/python, importlib.metadata distributions\n' + '\n'.join(p) + '\n')
        lockname = {'subcell-env': 'subcell', 'cytoself-env': 'cytoself'}.get(name, name)
        files = locked(lockname)
        conda_files = {f"{n}-{v}-{b}" for n, v, b, _ in c}
        in_lock = {f.rsplit('.', 1)[0] if f.endswith('.conda') else f.rsplit('.tar.bz2', 1)[0] for f in files if f.endswith(('.conda', '.tar.bz2'))}
        missing = sorted(conda_files - in_lock)
        extra = sorted(in_lock - conda_files)
        lines += [f'## {name}', '', f'- path: `{env}` -> `{real}`', f'- conda packages: {len(c)}; Python distributions: {len(p)}',
                  f'- against pixi.lock environment `{lockname}`: {len(conda_files & in_lock)} identical builds, '
                  f'{len(missing)} only in this env, {len(extra)} only in the lock', '']
        if missing or extra:
            lines += ['| only in env | only in lock |', '|---|---|']
            for i in range(max(len(missing), len(extra))):
                lines.append(f"| {missing[i] if i < len(missing) else ''} | {extra[i] if i < len(extra) else ''} |")
            lines.append('')
    (OUT / 'comparison.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
