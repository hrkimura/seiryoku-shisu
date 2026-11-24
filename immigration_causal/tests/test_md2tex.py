import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import md2tex  # noqa: E402
import muni_crime as mc  # noqa: E402


def test_inline_escapes_and_links():
    s = md2tex.inline("50% と [記事](https://x.org/a_b%20c) と *注*")
    assert r"50\%" in s
    assert r"\href{https://x.org/a_b%20c}{記事}" in s
    assert "*" not in s


def test_convert_structure():
    md = "# 題\n\n本文\n\n## 見出し\n\n- 項目1\n- 項目2\n\n| A | B |\n|---|---|\n| 1 | 2 |\n\n![x](images/a.png)\n*図1: 説明*\n\n終わり"
    t = md2tex.convert(md)
    assert r"\title{題}" in t and r"\section*{見出し}" in t
    assert t.count(r"\item ") == 2 and t.count(r"\begin{itemize}") == t.count(r"\end{itemize}") == 1
    assert r"A & B\\\midrule" in t and r"1 & 2\\" in t
    assert r"\includegraphics[width=\linewidth]{images/a.png}" in t and "図1: 説明" in t
    assert t.strip().endswith(r"\end{document}") and "終わり" in t


def test_chiba_reader(tmp_path, monkeypatch):
    rows = [[None] * 6 for _ in range(3)]
    rows.append([None, 1, "千葉市", None, None, 5912])
    rows.append([None, 2, None, "中央区", None, 1943])
    rows.append([None, 3, "銚子市", None, None, 300])
    rows.append([None, None, "印旛郡", None, None, 999])
    rows.append([None, 4, "酒々井町", None, None, 50])
    pd.DataFrame(rows).to_excel(tmp_path / "12_2099.xlsx", header=False, index=False)
    monkeypatch.setattr(mc, "RAW", tmp_path)
    out = mc.chiba(2099)
    m = mc.Matcher(12)
    assert out == {"12100": 5912, m.match("銚子市"): 300, m.match("酒々井町"): 50}
