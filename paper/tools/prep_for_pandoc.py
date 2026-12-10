"""Rewrite main.tex into a pandoc-friendly copy (used only by `make nolatex`).

* equation \tag{n}  ->  \qquad (n)      (pandoc drops \tag in docx output)
* tabular column specs -> p{} fractions so the docx tables get sensible widths
"""
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s = re.sub(r'\\tag\{([0-9]+)\}', r'\\qquad (\1)', s)
widths = {
    '{@{}llcll@{}}': '{p{0.21\\linewidth}p{0.07\\linewidth}p{0.05\\linewidth}p{0.20\\linewidth}p{0.40\\linewidth}}',
    '{@{}lccccccccc@{}}': '{p{0.16\\linewidth}' + 'p{0.093\\linewidth}' * 9 + '}',
    '{@{}clllcc@{}}': '{p{0.05\\linewidth}p{0.10\\linewidth}p{0.10\\linewidth}p{0.47\\linewidth}p{0.10\\linewidth}p{0.12\\linewidth}}',
}
for k, v in widths.items():
    assert s.count('\\begin{tabular}' + k) == 1, k
    s = s.replace('\\begin{tabular}' + k, '\\begin{tabular}' + v)
open(dst, 'w').write(s)
