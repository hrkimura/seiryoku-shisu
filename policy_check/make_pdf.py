"""note用の原稿(_for_note.md)から、確認用のPDFを作る。

使い方: python3 policy_check/make_pdf.py notes/xxx_draft_for_note.md
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PREAMBLE = r"""\documentclass[a4paper,11pt]{ltjsarticle}
\usepackage{geometry,enumitem,graphicx,float,hyperref}
\geometry{margin=25mm}
\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=black}
"""
_ESCAPE = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
           "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
_LINK = re.compile(r"\[([^\]]*)\]\(([^)]*)\)")


def escape(text: str) -> str:
    return "".join(_ESCAPE.get(c, c) for c in text)


def inline(text: str) -> str:
    out, pos = [], 0
    for m in _LINK.finditer(text):
        url = re.sub(r"([%#&])", r"\\\1", m[2])
        out += [escape(text[pos:m.start()]), rf"\href{{{url}}}{{{escape(m[1])}}}"]
        pos = m.end()
    return "".join(out) + escape(text[pos:])


def to_tex(note: str) -> str:
    body, in_list = [], False
    for line in note.splitlines():
        if in_list and not line.startswith("- "):
            body.append(r"\end{itemize}")
            in_list = False
        if line.startswith("# "):
            body.append(rf"\title{{{inline(line[2:])}}}\author{{}}\date{{}}\maketitle")
        elif line.startswith("## "):
            body.append(rf"\section*{{{inline(line[3:])}}}")
        elif line.startswith("- "):
            if not in_list:
                body.append(r"\begin{itemize}[nosep]")
                in_list = True
            body.append(r"\item " + inline(line[2:]))
        elif m := re.fullmatch(r"\[ここに画像: (.*)\]", line):
            body.append(rf"\begin{{center}}\includegraphics[width=\linewidth]{{images/{m[1]}}}\end{{center}}\nopagebreak")
        elif m := re.fullmatch(r"\[キャプション: (.*)\]", line):
            label, sep, rest = m[1].partition(": ")
            text = rf"\textbf{{{inline(label)}}}\quad {inline(rest)}" if sep else inline(label)
            body.append(rf"\begin{{center}}\begin{{minipage}}{{0.9\linewidth}}\small {text}\end{{minipage}}\end{{center}}")
        else:
            body.append(inline(line))
    if in_list:
        body.append(r"\end{itemize}")
    return PREAMBLE + "\\begin{document}\n" + "\n".join(body) + "\n\\end{document}\n"


def build(note_path: Path) -> Path:
    stem = note_path.stem.removesuffix("_for_note")
    tex = note_path.with_name(stem + ".tex")
    tex.write_text(to_tex(note_path.read_text(encoding="utf-8")), encoding="utf-8")
    subprocess.run(["lualatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
                   cwd=tex.parent, check=True, stdout=subprocess.DEVNULL)
    return tex.with_suffix(".pdf")


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
