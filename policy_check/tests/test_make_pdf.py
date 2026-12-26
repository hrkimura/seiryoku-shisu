import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import make_pdf


def test_inline_escapes_text_and_url():
    assert make_pdf.inline("5%増_[提言 #1](https://a.jp/b_%E3#x&y)と{0}") == (
        r"5\%増\_\href{https://a.jp/b_\%E3\#x\&y}{提言 \#1}と\{0\}")


def test_to_tex_blocks():
    note = "# 題\n\n## 節\n本文\n- a\n- b\n次\n[ここに画像: x_1.png]\n[キャプション: 図1: 5%]\n- 末"
    body = make_pdf.to_tex(note).split("\\begin{document}\n")[1].splitlines()
    assert body == [
        r"\title{題}\author{}\date{}\maketitle", "", r"\section*{節}", "本文", r"\begin{itemize}[nosep]",
        r"\item a", r"\item b", r"\end{itemize}", "次",
        r"\begin{center}\includegraphics[width=\linewidth]{images/x_1.png}\end{center}\nopagebreak",
        r"\begin{center}\begin{minipage}{0.9\linewidth}\small \textbf{図1}\quad 5\%\end{minipage}\end{center}", r"\begin{itemize}[nosep]", r"\item 末", r"\end{itemize}", r"\end{document}"]


def test_inline_keeps_text_around_two_links():
    assert make_pdf.inline("前[a](u)中[b](v)後") == r"前\href{u}{a}中\href{v}{b}後"


def test_caption_without_label():
    assert r"\small 出典 a\end{minipage}" in make_pdf.to_tex("[キャプション: 出典 a]")
