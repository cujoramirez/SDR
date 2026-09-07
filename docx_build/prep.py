"""Turn the IEEEtran .tex into a pandoc-friendly body for DOCX conversion."""
import re, sys

src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
blind = 'doubleblind' in src

title = re.search(r'\\title\{(.*?)\}\n', s, re.S).group(1).replace('\n', ' ').strip()
s = s[s.index('\\maketitle') + len('\\maketitle'):s.index('\\balance')]

# Abstract / keywords -> run-in bold labels, as IEEE prints them
s = re.sub(r'\\begin\{abstract\}(.*?)\\end\{abstract\}',
           lambda m: '\\textbf{Abstract---}' + ' '.join(m.group(1).split()), s, flags=re.S)
s = re.sub(r'\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}',
           lambda m: '\n\n\\textbf{Index Terms---}' + ' '.join(m.group(1).split()), s, flags=re.S)

# Figures: Word cannot embed PDF, and PNG twins already exist beside every figure.
s = s.replace('.pdf}}', '.png}}')
s = re.sub(r'\\centerline\{(\\includegraphics\[[^\]]*\]\{[^}]+\})\}', r'\\centering \1', s)
s = re.sub(r'\[width=[^\]]*\]', '', s)

# Cross-references: cleveref is unknown to pandoc and DOCX refs would not stay live.
fixed = {'fig:cd_models': 'Fig. 1', 'fig:shap_multi': 'Fig. 2', 'fig:cfcp': 'Fig. 3',
         'tab:datasets': 'Table I', 'tab:wp_results': 'Table II', 'tab:feature_groups': 'Table III',
         'sec:metric_groups': 'Section III-C', 'sec:method_interp': 'Section III-G',
         'sec:rq_tabpfn': 'Section IV-G', 'sec:shap_results': 'Section IV-E'}
s = re.sub(r'\\cref\{([^}]+)\}', lambda m: fixed.get(m.group(1), m.group(1)), s)
s = re.sub(r'\\label\{[^}]+\}', '', s)

# tab:datasets uses an array-package p{} column plus \newline in cells; both break the reader.
s = s.replace('{@{}lrrr>{\\raggedright\\arraybackslash}p{3.2cm}@{}}', '{@{}lrrrl@{}}')
s = s.replace(' \\newline ', ', ')
s = re.sub(r'\\setlength\{\\tabcolsep\}\{[^}]*\}', '', s)
s = s.replace('\\footnotesize', '').replace('\\centering', '')

# Plain tabular: booktabs rules and @{} padding are the two things generic
# LaTeX-to-Word converters mishandle most often. \hline is understood by all of them.
s = s.replace('\\toprule', '\\hline').replace('\\midrule', '\\hline').replace('\\bottomrule', '\\hline')
s = re.sub(r'\{@\{\}([lcrp][^}]*?)@\{\}\}', r'{\1}', s)

# Section numbering comes from the template's Heading1/Heading2 numbering
# (upperRoman "I." and upperLetter "A."), so no literal numbers are added here.

authors = ('Anonymous Author(s) \\\\ Affiliation withheld for double-blind review' if blind else
           'Hazwinda Zaira \\\\ Tjeng Wawan Cenggoro \\\\ '
           'Computer Science Department, School of Computer Science \\\\ '
           'Bina Nusantara University, Jakarta, Indonesia 11480 \\\\ '
           'hazwinda.zaira@binus.ac.id, tjeng.cenggoro@binus.ac.id')

# Self-contained preamble: no booktabs, no array, no cleveref, no custom column
# types, PNG figures only. Compiles in LaTeX and survives any converter.
PREAMBLE = ('\\documentclass[10pt,conference,a4paper]{IEEEtran}\n'
            '\\usepackage{cite}\n'
            '\\usepackage{amsmath,amssymb,amsfonts}\n'
            '\\usepackage{graphicx}\n'
            '\\usepackage{textcomp}\n'
            '\\graphicspath{{sdp_research/results/figures/}}\n')

open(out, 'w').write('%s\\title{%s}\n\\author{%s}\n\\begin{document}\n\\maketitle\n%s\n\\end{document}\n'
                     % (PREAMBLE, title, authors, s))
print("prepared:", out)
