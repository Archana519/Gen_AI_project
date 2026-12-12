#!/usr/bin/env bash
# Build the IEEE paper as PDF (pdflatex), Word (.docx via pandoc) and a LaTeX source ZIP.
set -e
cd "$(dirname "$0")/../paper"
pdflatex -interaction=nonstopmode main >/dev/null
bibtex main >/dev/null
pdflatex -interaction=nonstopmode main >/dev/null
pdflatex -interaction=nonstopmode main | grep -E "Output written|Error" || true

# Word version: flatten \input files, use PNG figures, convert with pandoc.
python3 - <<'PY'
import re, pathlib
p = pathlib.Path(".")
def flat(text):
    return re.sub(r"\\input\{([^}]+)\}",
                  lambda m: flat((p / (m.group(1) if m.group(1).endswith(".tex")
                                       else m.group(1) + ".tex")).read_text()), text)
t = (p / "main.tex").read_text()
t = flat(t)
t = re.sub(r"\\csname @@input\\endcsname (\S+)", lambda m: (p / m.group(1)).read_text(), t)
t = t.replace(".pdf}", ".png}")
t = t.replace("\\begin{table*}", "\\begin{table}").replace("\\end{table*}", "\\end{table}")
t = t.replace("\\begin{figure*}", "\\begin{figure}").replace("\\end{figure*}", "\\end{figure}")
(p / "_docx_main.tex").write_text(t)
PY
pandoc _docx_main.tex -o main.docx --citeproc --bibliography=references.bib \
  --csl=ieee.csl --resource-path=.:figures --metadata title="$(grep -oP '(?<=\\title\{).*(?=\})' main.tex | sed 's/--/–/g')" 2>&1 | grep -v "WARNING" || true
rm -f _docx_main.tex

# LaTeX source ZIP for submission
rm -f ../paper_latex_source.zip
zip -q -r ../paper_latex_source.zip main.tex abstract.tex body.tex results_macros.tex \
  table_*.tex references.bib figures/*.pdf figures/*.png main.bbl
echo "built: paper/main.pdf, paper/main.docx, paper_latex_source.zip"
