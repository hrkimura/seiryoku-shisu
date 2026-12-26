"""各党の主文書から、数字を含む文を機械的に抜き出す(PLAN.md の 4)。

出力
- output/claims.csv: 党・選挙つきの文
- output/claims_blind.csv: 党名を伏せ、順番を混ぜたもの(分類と判定はこちらで行う)
"""
from __future__ import annotations

import random
import re
import subprocess
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "manifestos" / "raw"
OUT = ROOT / "output"

PARTY_WORDS = [
    "自由民主党", "自民党", "自民", "公明党", "公明", "立憲民主党", "立憲", "中道改革連合", "中道",
    "日本維新の会", "維新", "国民民主党", "国民民主", "日本共産党", "共産党", "れいわ新選組", "れいわ",
    "参政党", "日本保守党", "保守党", "社会民主党", "社民党", "社民", "チームみらい", "みらい",
]
_YEAR = re.compile(r"(?:19|20)\d{2}\s*年度?")
_ORDINAL = re.compile(r"第\s*\d+\s*(?:条|項|号|次|回|期|弾)|\d+\s*条")
# 選挙の公約ではなく、党の政策の総覧(自民の J-ファイル)。文字の量で選ぶと公約より先に選ばれてしまう
# 保守のウェブページは、取得した時点で選挙の後の版(2026年8月改訂)に変わっていた
EXCLUDE = {"2025参_自民_政策集PDF.txt", "2026衆_保守_詳細.txt", "2026衆_保守_簡易.txt"}
_JAPANESE = re.compile(r"[ぁ-ヿ一-鿿]")
_DIGIT = re.compile(r"\d")
# 数字を含むが、数量を述べていない部分。抜き出すかどうかの判断からだけ除き、文そのものは変えない
_NOT_QUANTITY = re.compile("|".join([
    r"<[^>]*>", r"\]\([^)]*\)", r"https?://[^\s)」]+",            # HTMLのタグ、リンク先、URL
    r"【\d+\s*本の矢】", r"(?:令\s*和|平成|昭和)\s*\d+\s*年度?", r"\d+\s*月\s*\d+\s*日",
    r"(?<![A-Za-z])P\.?\s*\d+(?:の\d+)*", r"\(\d+\)(?:の\d+)*",                        # 参照ページ、(1) の形の番号
    r"(?<![\d.])\d+(?:-\d+)*[.、](?!\s*\d)",                    # 「468. 」「6-1. 」の形の項目番号
    r"(?<![\d.])\d+(?:-\d+)*\.\s+(?=\d)",                      # 「3. 100人」の「3. 」
    r"^[#*\s・●○◆■]*\d+(?:-\d+)*\)",                           # 行の頭の「3)」
    r"(?<![A-Za-z])(?:CO2|G7|G20|5G|6G|Web3|H2)(?![A-Za-z\d])",
]))
_CONTENTS_LINE = re.compile(r"\.{6,}")  # 目次の点線
_CIRCLED = {ord("①") + i: f"({i + 1})" for i in range(20)}
_SITE_BUTTON = re.compile(r"💬\s*このセクションへの提案を見る\(\d+件\)")
# norm で「！」「？」は半角になる。URLの中の「?」では切らない
_SPLIT = re.compile(r"(?<=。)|(?<=[ぁ-ヿ一-鿿%)」][!?])|\n")


def norm(s: str) -> str:
    # NFKC は「①」を「1」にするので、先に番号だと分かる形にしておく
    return unicodedata.normalize("NFKC", s.translate(_CIRCLED))


def drop_furniture(text: str) -> str:
    """PDFの各ページ(改ページ文字で区切られている)から、ページ番号と、多くのページで繰り返す見出しを除く。

    社民党のPDFのように本文の数字が1行に1字ずつ出ることがあるので、数字だけの行はページの端のものだけを除く。
    繰り返す見出しは、6字以上ならページのどこにあっても除く(取り出す順番しだいで途中に出ることがある)。
    """
    pages = [[x.strip() for x in p.splitlines() if x.strip()] for p in text.split("\f")]
    if len(pages) == 1:
        return text

    def key(line: str) -> str:
        return re.sub(r"[\d\s]", "", line)

    seen = Counter(k for p in pages for k in {key(x) for i, x in enumerate(p) if i < 3 or i >= len(p) - 3 or len(key(x)) >= 6} if k)
    repeated = {k for k, n in seen.items() if n >= max(3, len(pages) / 3)}
    out = []
    for p in pages:
        edge = {i for i in range(len(p)) if i < 3 or i >= len(p) - 3}
        p = [x for i, x in enumerate(p) if key(x) not in repeated or (i not in edge and len(key(x)) < 6)]
        while p and not key(p[0]):
            p = p[1:]
        while p and not key(p[-1]):
            p = p[:-1]
        out.append("\n".join(p))
    return "\n".join(out)


def doc_key(path: Path) -> tuple[str, str]:
    election, party = path.stem.split("_")[:2]
    return election, party


def pdf_pages(pdf: Path) -> int | None:
    if not pdf.exists():
        return None
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    m = re.search(r"Pages:\s+(\d+)", out)
    return int(m.group(1)) if m else None


def nikkei_copies(raw: Path) -> set[str]:
    """日経が掲載した写しのうち、党のサイトに同じページ数のPDFがあるもの(同じ文書なので党の方を使う)。"""
    own: dict[tuple[str, str], set[int]] = {}
    for pdf in raw.glob("*.pdf"):
        if "_日経" not in pdf.stem:
            own.setdefault(doc_key(pdf), set()).add(pdf_pages(pdf))
    return {pdf.with_suffix(".txt").name for pdf in raw.glob("*_日経*.pdf")
            if pdf_pages(pdf) in own.get(doc_key(pdf), set())}


def main_documents(raw: Path = RAW) -> dict[tuple[str, str], Path]:
    """党・選挙ごとに、文字の量が一番多い文書(PLAN.md の 1)。"""
    best: dict[tuple[str, str], tuple[int, Path]] = {}
    skip = EXCLUDE | nikkei_copies(raw)
    for p in sorted(raw.glob("*.txt")):
        if p.name in skip:
            continue
        n = len(re.sub(r"\s", "", p.read_text("utf-8", "ignore")))
        k = doc_key(p)
        if k not in best or n > best[k][0]:
            best[k] = (n, p)
    return {k: p for k, (n, p) in best.items()}


def join_lines(text: str) -> str:
    """PDFの行の折り返しをつなぐ。箇条書きの記号で始まる行と、空行の後の行は新しい文とみなす。"""
    out: list[str] = []
    for line in _SITE_BUTTON.sub("\n\n", norm(text)).splitlines():
        s = line.strip()
        if not s or _CONTENTS_LINE.search(s):
            out.append("\n")
            continue
        if out and out[-1] != "\n" and not out[-1].endswith(("。", "!", "?")) \
                and (s == "・" or not re.match(r"[・●○〇◆■▶▸※]|【|\d+[.)](?!\d)|\(\d+\)", s)):
            out[-1] += s
        else:
            out.append(s)
    return "\n".join(x for x in out if x != "\n")


def sentences(text: str, wrapped: bool = True) -> list[str]:
    """文に分ける。wrapped は、行が紙面の幅で折り返されているか(PDF)。ウェブページの改行は、どれも本当の区切り。"""
    parts = _SPLIT.split(join_lines(text) if wrapped else _SITE_BUTTON.sub("\n", norm(text)))
    return [re.sub(r"\s+", " ", p).strip() for p in parts if p and p.strip()]


def has_number(s: str) -> bool:
    """年や条文・回次・項目の番号(「2025年」「第4条」「468. 」など)を除いて、数字を含むか。"""
    return bool(_DIGIT.search(_ORDINAL.sub("", _YEAR.sub("", _NOT_QUANTITY.sub("", norm(s))))))


def mask(s: str) -> str:
    for w in sorted(PARTY_WORDS, key=len, reverse=True):
        s = s.replace(w, "○○")
    return s


def extract(docs: dict[tuple[str, str], Path]) -> pd.DataFrame:
    rows = []
    for (election, party), path in sorted(docs.items()):
        seen: set[str] = set()
        text = drop_furniture(path.read_text("utf-8", "ignore"))
        for s in sentences(text, wrapped=path.with_suffix(".pdf").exists()):
            if has_number(s) and _JAPANESE.search(s) and s not in seen:
                seen.add(s)
                rows.append({"election": election, "party": party, "doc": path.name, "sentence": s})
    d = pd.DataFrame(rows)
    d.insert(0, "id", range(len(d)))
    return d


def blind(d: pd.DataFrame, seed: int = 20261124) -> pd.DataFrame:
    order = list(d.index)
    random.Random(seed).shuffle(order)
    b = d.loc[order, ["id", "sentence"]].copy()
    b["sentence"] = b["sentence"].map(mask)
    return b.reset_index(drop=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    docs = main_documents()
    d = extract(docs)
    d.to_csv(OUT / "claims.csv", index=False)
    blind(d).to_csv(OUT / "claims_blind.csv", index=False)
    print(d.groupby(["election", "party"]).agg(doc=("doc", "first"), n=("id", "size")).to_string())
