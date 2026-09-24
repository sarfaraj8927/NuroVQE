#!/usr/bin/env python3
"""Build THESIS.tex and THESIS.pdf from THESIS.md.

Usage:  python3 tools/build_thesis_pdf.py

The script performs three steps.

1.  The Markdown source is pre-processed: the title block is removed (it is
    typeset as a title page instead), the hand-written chapter and section
    numbers are stripped so that LaTeX may number them itself, the front
    matter becomes unnumbered chapters, the table of contents is replaced by
    \\tableofcontents, and the appendices are placed after \\appendix.
2.  pandoc converts the pre-processed Markdown to a LaTeX body.
3.  The body is wrapped in a thesis preamble, the Unicode mathematics and
    typography of the Markdown is mapped onto LaTeX commands (so that the
    file compiles under pdfLaTeX as well as XeLaTeX / LuaLaTeX), and the
    resulting THESIS.tex is compiled to THESIS.pdf.

Requirements: pandoc (or the pypandoc_binary wheel) and a LaTeX engine
(tectonic, latexmk, xelatex or pdflatex).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "THESIS.md")
TEX = os.path.join(ROOT, "THESIS.tex")
PDF = os.path.join(ROOT, "THESIS.pdf")

TITLE = ("NeuroVQE: Automated, Noise-Aware Design of Variational Quantum "
         "Circuits for Molecular Simulation, with a Machine-Checked "
         "Mathematical Foundation")


# --------------------------------------------------------------------------
# 1. Markdown pre-processing
# --------------------------------------------------------------------------

def preprocess(md: str) -> str:
    lines = md.split("\n")
    out: list[str] = []

    # Drop the title block: everything before the first "## " heading.
    first = next(i for i, l in enumerate(lines) if l.startswith("## "))
    lines = lines[first:]

    in_code = False
    in_toc = False
    appendix_done = False
    body_started = False

    for line in lines:
        if line.startswith("```"):
            in_code = not in_code
            out.append(line)
            continue
        if in_code:
            out.append(line)
            continue

        # The hand-written table of contents is replaced by \tableofcontents.
        if line.strip() == "## Table of Contents":
            out += ["```{=latex}", r"\tableofcontents", "```", ""]
            in_toc = True
            continue
        if in_toc:
            if re.match(r"^#{1,3} ", line):
                in_toc = False
            else:
                continue

        m = re.match(r"^# Chapter \d+\.\s*(.*)$", line)
        if m:
            body_started = True
            out.append("# " + m.group(1))
            continue

        m = re.match(r"^# Appendix ([A-Z])\.\s*(.*)$", line)
        if m:
            if not appendix_done:
                out += ["```{=latex}", r"\appendix", "```", ""]
                appendix_done = True
            out.append("# " + m.group(2))
            continue

        if re.match(r"^# References\s*$", line):
            out.append("# References {-}")
            continue

        m = re.match(r"^## \d+\.\d+\s+(.*)$", line)
        if m:
            out.append("## " + m.group(1))
            continue

        m = re.match(r"^### \d+\.\d+\.\d+\s+(.*)$", line)
        if m:
            out.append("### " + m.group(1))
            continue

        m = re.match(r"^### (B\d+\..*)$", line)
        if m:
            out.append("### " + m.group(1) + " {-}")
            continue

        # Front matter: promote the level-two headings to unnumbered chapters.
        m = re.match(r"^## (.*)$", line)
        if m and not body_started:
            out.append("# " + m.group(1) + " {-}")
            continue

        # Horizontal rules are used as separators in the Markdown only.
        if line.strip() == "---":
            out.append("")
            continue

        out.append(line)

    return "\n".join(out)


# --------------------------------------------------------------------------
# 2. pandoc
# --------------------------------------------------------------------------

def pandoc_path() -> str:
    exe = shutil.which("pandoc")
    if exe:
        return exe
    try:
        import pypandoc  # type: ignore
        return pypandoc.get_pandoc_path()
    except Exception as exc:  # pragma: no cover
        raise SystemExit("pandoc not found: %s" % exc)


def to_latex_body(md: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "thesis.md")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(md)
        cmd = [pandoc_path(), "-f",
               "markdown+pipe_tables+raw_attribute+tex_math_dollars",
               "-t", "latex", "--top-level-division=chapter",
               "--wrap=preserve", src]
        return subprocess.run(cmd, check=True, capture_output=True,
                              text=True).stdout


# --------------------------------------------------------------------------
# 3. Unicode -> LaTeX, preamble, compilation
# --------------------------------------------------------------------------

SUPERSCRIPTS = {"\u2070": "0", "\u00b9": "1", "\u00b2": "2", "\u00b3": "3",
                "\u2074": "4", "\u2075": "5", "\u2076": "6", "\u2077": "7",
                "\u2078": "8", "\u2079": "9", "\u207b": "-", "\u207a": "+",
                "\u207f": "n"}
SUBSCRIPTS = {"\u2080": "0", "\u2081": "1", "\u2082": "2", "\u2083": "3",
              "\u2084": "4", "\u2085": "5", "\u2086": "6", "\u2087": "7",
              "\u2088": "8", "\u2089": "9", "\u208b": "-", "\u1d62": "i"}

SIMPLE = {
    "\u2014": r"---",
    "\u2013": r"--",
    "\u2026": r"\ldots{}",
    "\u00a0": "~",
    "\u00b7": r"\ensuremath{\cdot}",
    "\u2212": r"\ensuremath{-}",
    "\u00d7": r"\ensuremath{\times}",
    "\u00b1": r"\ensuremath{\pm}",
    "\u2264": r"\ensuremath{\leq}",
    "\u2265": r"\ensuremath{\geq}",
    "\u2248": r"\ensuremath{\approx}",
    "\u221d": r"\ensuremath{\propto}",
    "\u2208": r"\ensuremath{\in}",
    "\u2286": r"\ensuremath{\subseteq}",
    "\u2192": r"\ensuremath{\rightarrow}",
    "\u2202": r"\ensuremath{\partial}",
    "\u2020": r"\ensuremath{\dagger}",
    "\u00bd": r"\ensuremath{\tfrac{1}{2}}",
    "\u2032": r"\ensuremath{{}^{\prime}}",
    "\u27e8": r"\ensuremath{\langle}",
    "\u27e9": r"\ensuremath{\rangle}",
    "\u03b1": r"\ensuremath{\alpha}",
    "\u03b2": r"\ensuremath{\beta}",
    "\u03b3": r"\ensuremath{\gamma}",
    "\u03b4": r"\ensuremath{\delta}",
    "\u03b5": r"\ensuremath{\varepsilon}",
    "\u03b7": r"\ensuremath{\eta}",
    "\u03b8": r"\ensuremath{\theta}",
    "\u03bb": r"\ensuremath{\lambda}",
    "\u03bc": r"\ensuremath{\mu}",
    "\u03c0": r"\ensuremath{\pi}",
    "\u03c3": r"\ensuremath{\sigma}",
    "\u03c8": r"\ensuremath{\psi}",
    "\u0394": r"\ensuremath{\Delta}",
    "\u0398": r"\ensuremath{\Theta}",
    "\u039b": r"\ensuremath{\Lambda}",
    "\u03a0": r"\ensuremath{\Pi}",
    "\u03a3": r"\ensuremath{\Sigma}",
    "\u00c5": r"\AA{}",
    "\u00e4": r'\"{a}',
    "\u00a7": r"\S{}",
    "\u0302": "",          # stray combining circumflex
}


def unicodify(tex: str) -> str:
    # Runs of super/subscript characters become a single script group.
    def repl_sup(m: re.Match) -> str:
        return r"\ensuremath{^{%s}}" % "".join(
            SUPERSCRIPTS[c] for c in m.group(0))

    def repl_sub(m: re.Match) -> str:
        return r"\ensuremath{_{%s}}" % "".join(
            SUBSCRIPTS[c] for c in m.group(0))

    tex = tex.replace("H\u0302", r"\ensuremath{\hat{H}}")
    tex = re.sub("[" + "".join(SUPERSCRIPTS) + "]+", repl_sup, tex)
    tex = re.sub("[" + "".join(SUBSCRIPTS) + "]+", repl_sub, tex)
    for src, dst in SIMPLE.items():
        tex = tex.replace(src, dst)

    left = sorted({c for c in tex if ord(c) > 127})
    if left:
        sys.stderr.write("warning: unmapped characters %r\n" % left)
    return tex


PREAMBLE = r"""%% THESIS.tex --- generated from THESIS.md by tools/build_thesis_pdf.py
%% Compiles with pdflatex, xelatex, lualatex or tectonic.
\documentclass[12pt,a4paper,oneside]{report}

\usepackage{iftex}
\ifPDFTeX
  \usepackage[T1]{fontenc}
  \usepackage[utf8]{inputenc}
  \usepackage{lmodern}
  \usepackage{textcomp}
\else
  \usepackage{fontspec}
\fi
\usepackage[english]{babel}
\usepackage{amsmath,amssymb}
\usepackage[a4paper,margin=1in]{geometry}
\usepackage{longtable,booktabs,array,calc}
\usepackage{graphicx}
\usepackage{fancyvrb}
\usepackage{enumitem}
\usepackage{microtype}
\usepackage{setspace}
\usepackage{etoolbox}
\usepackage[hidelinks,bookmarksnumbered]{hyperref}

\setlength{\emergencystretch}{3em}
\onehalfspacing
\setlist{itemsep=2pt,topsep=4pt}
\setcounter{tocdepth}{2}
\setcounter{secnumdepth}{3}

%% pandoc helpers
\providecommand{\tightlist}{%
  \setlength{\itemsep}{0pt}\setlength{\parskip}{0pt}}
\providecommand{\real}[1]{#1}
\providecommand{\passthrough}[1]{#1}
\providecommand{\pandocbounded}[1]{#1}

%% all tables are set small, and may break across pages
\AtBeginEnvironment{longtable}{\small}

\hypersetup{pdftitle={TITLEHERE},pdfauthor={Sarfaraj}}

\begin{document}

\begin{titlepage}
\centering
\vspace*{1.5cm}
{\LARGE\bfseries TITLEHERE\par}
\vspace{1.5cm}
{\large\itshape A thesis submitted in partial fulfilment of the requirements\\
for the degree of Master of Science / Research Dissertation\par}
\vspace{2cm}
{\large\textbf{Submitted by}\\[0.3em] Sarfaraj\par}
\vspace{1cm}
{\large\textbf{Supervisor}\\[0.3em] Dr.\ Soamdeep Singha\par}
\vspace{1.5cm}
{\large Department of Physics / Computer Science\\
Vidyasagar University, Midnapore, West Bengal, India\par}
\vfill
{\large Prepared for presentation at the InnoQuest / ANVESHAN 2026\\
Innovation Summit, Inter-disciplinary Research track\par}
\vspace{1cm}
\end{titlepage}

\pagenumbering{roman}
"""

MIDMATTER = r"""
\cleardoublepage
\pagenumbering{arabic}
"""


def assemble(body: str) -> str:
    pre = PREAMBLE.replace("TITLEHERE", TITLE)
    # arabic page numbers start at the first chapter (Introduction)
    marker = r"\chapter{Introduction}"
    if marker in body:
        body = body.replace(marker, MIDMATTER + marker, 1)
    return pre + "\n" + body + "\n\\end{document}\n"


def compile_pdf(tex_path: str) -> None:
    workdir = os.path.dirname(tex_path)
    if shutil.which("tectonic"):
        cmd = ["tectonic", "-X", "compile", "--keep-logs", "--reruns", "3",
               tex_path]
        if subprocess.run(cmd, cwd=workdir).returncode == 0:
            return
        cmd = ["tectonic", "--keep-logs", "--reruns", "3", tex_path]
        subprocess.run(cmd, cwd=workdir, check=True)
        return
    if shutil.which("latexmk"):
        subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode",
                        tex_path], cwd=workdir, check=True)
        return
    for engine in ("xelatex", "pdflatex"):
        if shutil.which(engine):
            for _ in range(3):
                subprocess.run([engine, "-interaction=nonstopmode", tex_path],
                               cwd=workdir, check=False)
            return
    raise SystemExit("no LaTeX engine found")


def main() -> None:
    with open(SRC, encoding="utf-8") as fh:
        md = fh.read()
    body = to_latex_body(preprocess(md))
    tex = unicodify(assemble(body))
    with open(TEX, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print("wrote", TEX)
    compile_pdf(TEX)
    print("wrote", PDF)


if __name__ == "__main__":
    main()
