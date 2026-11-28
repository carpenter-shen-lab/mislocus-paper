"""List every number quoted in the paper's main text, captions and response letter, with its sentence.

Reads the current files of the local preprint clone. LaTeX: drops comments, \\rbdel{...} (deleted text), \\label/\\ref/
\\cite arguments, \\input/\\includegraphics paths and lengths in optional arguments. Numbers inside \\rbadd{...} are
marked as added text. Markdown: drops code spans.
Usage: python extract_numbers.py [--paper DIR] [--out numbers.tsv]
"""
from __future__ import annotations
import sys as _sys, pathlib as _pl  # legacy roots of the original analysis host, resolved by paper/paths.py
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[1]))
from paths import WORK, RUN002, RC  # noqa: E402,F401

import argparse
import csv
import re
from pathlib import Path

FILES = ['0_abstract.tex', '1_introduction.tex', '3_dataset.tex', '4_results.tex', '5_discussion.tex',
         'sections/*.tex', 'rebuttal/RESPONSE_LETTER.md']
NUM = re.compile(r'(?<![\w.])[-−–]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s?%|\\%)?')


def drop_braced(text: str, macro: str, keep: bool = False) -> str:
    out, i = [], 0
    pat = re.compile(r'\\' + macro + r'\s*(\[[^\]]*\])?\{')
    while True:
        m = pat.search(text, i)
        if not m:
            out.append(text[i:]); break
        out.append(text[i:m.start()])
        depth, j = 1, m.end()
        while j < len(text) and depth:
            depth += {'{': 1, '}': -1}.get(text[j], 0) if text[j - 1] != '\\' else 0
            j += 1
        if keep:
            out.append('\u27e6' + text[m.end():j - 1] + '\u27e7')
        i = j
    return ''.join(out)


def clean_tex(text: str) -> str:
    text = re.sub(r'(?<!\\)%.*', '', text)
    text = drop_braced(text, 'rbdel')
    text = drop_braced(text, 'rbnote')
    for macro in ('label', 'ref', 'autoref', 'cref', 'Cref', 'eqref', 'cite', 'citep', 'citet', 'input', 'includegraphics',
                  'hspace', 'vspace', 'setlength', 'resizebox', 'begin', 'end', 'multicolumn', 'cmidrule', 'arraystretch',
                  'url', 'href', 'textwidth', 'linewidth', 'columnwidth'):
        text = drop_braced(text, macro)
    text = drop_braced(text, 'rbadd', keep=True)
    text = re.sub(r'\[[\d.]+\\(?:textwidth|linewidth|columnwidth)\]', '', text)
    text = re.sub(r'\\textminus(?![a-zA-Z])\s*', '-', text)   # text-mode minus (Table 11 at 4e8a88f) keeps its sign
    text = re.sub(r'\\[a-zA-Z]+\*?', ' ', text)
    return text


def sentences(text: str):
    for para in re.split(r'\n\s*\n', text):
        para = ' '.join(para.split())
        for s in re.split(r'(?<=[.!?])\s+(?=[A-Z(\\])', para):
            yield s


def extract(paper: Path):
    rows = []
    for pat in FILES:
        for f in sorted(paper.glob(pat)):
            raw = f.read_text()
            text = clean_tex(raw) if f.suffix == '.tex' else re.sub(r'`[^`]*`', '', raw)
            for s in sentences(text):
                added = '\u27e6' in s or f.suffix == '.md'
                for m in NUM.finditer(s.replace('\u27e6', '').replace('\u27e7', '')):
                    tok = m.group(0).strip()
                    if re.fullmatch(r'(19|20)\d\d', tok) or re.fullmatch(r'[-−–]', tok):
                        continue
                    rows.append({'file': str(f.relative_to(paper)), 'number': tok, 'added': added,
                                 'context': s.replace('\u27e6', '').replace('\u27e7', '')[:400]})
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--paper', type=Path, default=Path(__import__('os').environ.get('MISLOCUS_PAPER', WORK + 'overleaf-iclr-revision')))
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    rows = extract(a.paper)
    if a.out:
        with open(a.out, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['file', 'number', 'added', 'context'], delimiter='\t'); w.writeheader(); w.writerows(rows)
    from collections import Counter
    print(len(rows), 'numbers;', Counter(r['file'] for r in rows))
