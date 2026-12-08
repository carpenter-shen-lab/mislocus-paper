"""Inventory of every numeral in the live paper text (issue #39 number audit).

Scope: every .tex file the paper \\inputs that is not a generated asset (generated assets under figures/ are verified byte
for byte by rebuild_paper_assets.py): 0-5, 6_appendix, 6-1 ... 6-5 (including the typed tables of 6-5) and the
sections/*.tex files that are \\input (captions and typed tables). Skipped: comments, \\iffalse ... \\fi, \\rbdel{} and
\\rbnote{} text, \\label/\\ref/\\cite/\\input/\\includegraphics/\\url arguments, \\begin/\\end and \\multicolumn/\\cmidrule
arguments, LaTeX lengths (pt, em, ex, cm, mm, in, \\textwidth fractions), and citation years. Removed text is blanked
in place, so every numeral keeps its file:line.
Usage: python number_inventory.py PAPER_DIR OUT_CSV
"""
import csv
import re
import sys
from pathlib import Path

NUM = re.compile(r'(?<![\w.\\])[-−–]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s?%|\\%)?')
DROP = ('rbdel', 'rbnote', 'label', 'ref', 'autoref', 'cref', 'Cref', 'eqref', 'cite', 'citep', 'citet', 'citealp', 'input',
        'includegraphics', 'hspace', 'vspace', 'setlength', 'resizebox', 'begin', 'end', 'cmidrule', 'url', 'href',
        'arraystretch', 'adjustbox', 'scalebox', 'raisebox', 'rule', 'bibliographystyle', 'bibliography', 'usepackage',
        'subsection', 'subsubsection', 'section', 'paragraph', 'renewcommand', 'newcommand')


def blank(s):
    return re.sub(r'[^\n]', ' ', s)


def drop_braced(text, macro):
    pat = re.compile(r'\\' + macro + r'\*?\s*(\[[^\]]*\])?\{')
    out, i = [], 0
    while True:
        m = pat.search(text, i)
        if not m:
            out.append(text[i:])
            break
        out.append(text[i:m.start()])
        depth, j = 1, m.end()
        while j < len(text) and depth:
            if text[j - 1] != '\\':
                depth += {'{': 1, '}': -1}.get(text[j], 0)
            j += 1
        keep = macro in ('subsection', 'subsubsection', 'section', 'paragraph')   # headings: keep the words, drop optional args
        out.append(blank(text[m.start():m.end()]) + text[m.end():j - 1] + ' ' if keep else blank(text[m.start():j]))
        i = j
    return ''.join(out)


def clean(text):
    text = re.sub(r'(?<!\\)%[^\n]*', lambda m: blank(m.group(0)), text)
    text = re.sub(r'\\iffalse\b.*?\\fi\b', lambda m: blank(m.group(0)), text, flags=re.S)
    for macro in DROP:
        text = drop_braced(text, macro)
    text = re.sub(r'\\multicolumn\{\d+\}\{[^}]*\}', lambda m: blank(m.group(0)), text)
    text = re.sub(r'[-\d.]+\s*(?:pt|em|ex|cm|mm|in|bp)\b', lambda m: blank(m.group(0)), text)
    text = re.sub(r'[\d.]+\\(?:textwidth|linewidth|columnwidth|textheight)', lambda m: blank(m.group(0)), text)
    text = re.sub(r'\[[^\]\n]*(?:width|height|scale)=[^\]\n]*\]', lambda m: blank(m.group(0)), text)
    text = re.sub(r'\(\s*-?[\d.]+\s*,\s*-?[\d.]+\s*\)|sep\s*=\s*-?[\d.]+', lambda m: blank(m.group(0)), text)   # TikZ coordinates and options
    text = re.sub(r'\\textminus(?![a-zA-Z])', ' ' * 9 + '-', text)   # text-mode minus keeps its sign (same length, lines unchanged)
    text = re.sub(r'\\[a-zA-Z]+\*?', lambda m: blank(m.group(0)), text)
    return text


def files(P):
    seen = []

    def walk(name):
        f = P / (name if name.endswith('.tex') else name + '.tex')
        if not f.is_file() or f in seen or 'figures/' in name or 'tables/' in name:
            return
        seen.append(f)
        raw = f.read_text()
        live = re.sub(r'(?<!\\)%[^\n]*', '', raw)
        live = re.sub(r'\\iffalse\b.*?\\fi\b', '', live, flags=re.S)
        for m in re.finditer(r'\\input\{([^}]+)\}', live):
            walk(m.group(1))

    walk('main.tex')
    return [f for f in seen if f.name != 'main.tex']


def inventory(P):
    """[{file, line, number, sentence}] for every numeral of the live paper text under P."""
    P = Path(P)
    rows = []
    for f in files(P):
        raw = f.read_text()
        text = clean(raw)
        lines = raw.split('\n')
        starts = [0]
        for l in lines:
            starts.append(starts[-1] + len(l) + 1)
        for m in NUM.finditer(text):
            tok = m.group(0).strip()
            if re.fullmatch(r'(19|20)\d\d', tok) or re.fullmatch(r'[-−–]', tok):
                continue
            line = next(i for i in range(len(starts) - 1) if starts[i] <= m.start() < starts[i + 1]) + 1
            a = max(text.rfind('. ', 0, m.start()), text.rfind('\n\n', 0, m.start()), m.start() - 300)
            b = text.find('. ', m.end())
            b = m.end() + 200 if b < 0 or b - m.end() > 250 else b + 1
            ctx = ' '.join(text[a + 1:b].split())
            rows.append({'file': str(f.relative_to(P)), 'line': line, 'number': tok, 'sentence': ctx})
    return rows


if __name__ == '__main__':
    P, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    rows = inventory(P)
    with open(OUT, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['file', 'line', 'number', 'sentence'])
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    for k, v in sorted(Counter(r['file'] for r in rows).items()):
        print(f'{k}: {v}')
    print('total', len(rows))
