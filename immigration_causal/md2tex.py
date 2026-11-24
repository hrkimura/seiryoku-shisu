"""notes の記事の下書き(md)を、PDF確認用の TeX(ltjsarticle)にする。見出し・箇条書き・表・図・リンクだけに対応。"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def inline(s: str) -> str:
    s = s.replace("%", r"\%").replace("&", r"\&").replace("#", r"\#").replace("_", r"\_")

    def link(m: re.Match) -> str:
        url = m.group(2).replace(r"\%", "%").replace(r"\_", "_").replace(r"\#", "#")
        return r"\href{" + url + "}{" + m.group(1) + "}"

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", link, s)
    return re.sub(r"\*([^*]+)\*", r"\1", s)


def convert(md: str) -> str:
    lines = md.splitlines()
    out = [r"\documentclass[a4paper,11pt]{ltjsarticle}",
           r"\usepackage{geometry,enumitem,graphicx,float,caption,hyperref,booktabs}",
           r"\geometry{margin=25mm}", r"\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=black}",
           r"\title{" + lines[0][2:] + r"}\author{}\date{}", r"\begin{document}", r"\maketitle"]
    i, inlist = 1, False
    while i < len(lines):
        line = lines[i]
        if inlist and not line.startswith("- "):
            out.append(r"\end{itemize}")
            inlist = False
        if line.startswith("## "):
            out.append(r"\section*{" + line[3:] + "}")
        elif line.startswith("- "):
            if not inlist:
                out.append(r"\begin{itemize}[nosep]")
                inlist = True
            out.append(r"\item " + inline(line[2:]))
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                if not re.match(r"^\|[-|: ]+\|$", lines[i]):
                    rows.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            cols = {2: r"p{0.32\linewidth}p{0.6\linewidth}", 3: r"p{0.28\linewidth}cp{0.56\linewidth}"}[len(rows[0])]
            out.append(r"\begin{table}[H]\centering\small\begin{tabular}{" + cols + r"}\toprule")
            out.append(" & ".join(inline(c) for c in rows[0]) + r"\\\midrule")
            out += [" & ".join(inline(c) for c in r) + r"\\" for r in rows[1:]]
            out.append(r"\bottomrule\end{tabular}\end{table}")
            continue
        elif line.startswith("!["):
            path = re.search(r"\(([^)]+)\)", line).group(1)
            cap = lines[i + 1].strip("*") if i + 1 < len(lines) else ""
            out.append(r"\begin{figure}[H]\centering\includegraphics[width=\linewidth]{" + path
                       + r"}\caption*{\small " + inline(cap) + r"}\end{figure}")
            i += 2
            continue
        else:
            out.append(inline(line))
        i += 1
    if inlist:
        out.append(r"\end{itemize}")
    out.append(r"\end{document}")
    return "\n".join(out)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    src.with_suffix(".tex").write_text(convert(src.read_text(encoding="utf-8")), encoding="utf-8")
