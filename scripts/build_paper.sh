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
python3 - <<'PY'
import re, json
s = open("main.tex", encoding="utf-8").read()
title = re.search(r"\\title\{(.*?)\}\n", s, re.S).group(1).replace("--", "\u2013")
names = re.findall(r"\\IEEEauthorblockN\{(.*?)\}", s)
aff = "Department of Information Technology, Chaitanya Bharathi Institute of Technology (CBIT), Hyderabad, India"
emails = re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", s)
rolls = re.findall(r"Roll No\.: *([0-9A-Za-z]+)", s)
authors = [n + (f", Roll No. {rolls[i]}" if i < len(rolls) else "")
           + (f" ({emails[i]})" if i < len(emails) else "") for i, n in enumerate(names)]
open("_docx_meta.yaml", "w", encoding="utf-8").write(
    "title: " + json.dumps(title, ensure_ascii=False) + "\nauthor:\n"
    + "".join("  - " + json.dumps(a, ensure_ascii=False) + "\n" for a in authors)
    + "subtitle: " + json.dumps(aff) + "\n")
m = open("_docx_main.tex", encoding="utf-8").read()
m = re.sub(r"\\author\{.*?\\maketitle", r"\\maketitle", m, flags=re.S)
open("_docx_main.tex", "w", encoding="utf-8").write(m)
PY
pandoc _docx_main.tex -o main.docx --citeproc --bibliography=references.bib \
  --csl=ieee.csl --resource-path=.:figures --metadata-file=_docx_meta.yaml 2>&1 | grep -v "WARNING" || true
rm -f _docx_main.tex _docx_meta.yaml

# LaTeX source ZIP for submission
rm -f ../paper_latex_source.zip
zip -q -r ../paper_latex_source.zip main.tex abstract.tex body.tex results_macros.tex results_section.tex conclusion.tex \
  table_*.tex references.bib figures/*.pdf figures/*.png main.bbl
echo "built: paper/main.pdf, paper/main.docx, paper_latex_source.zip"
