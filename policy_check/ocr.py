"""文字の取れない画像のPDFを、tesseract で文字にする(PLAN.md の 1)。

結果は元の .txt を置き換える。どのファイルを文字認識したかは manifestos/ocr_log.csv に残す。
1ページずつ並列に処理し、ページの結果をキャッシュするので、途中で止まっても続きから再開できる。
"""
from __future__ import annotations

import csv
import os
import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "manifestos" / "raw"
CACHE = ROOT / "manifestos" / "ocr_pages"
LOG = ROOT / "manifestos" / "ocr_log.csv"
WORKERS = 6  # 8コアのうち2つは空ける
MIN_CHARS_PER_PAGE = 100
# https://github.com/tesseract-ocr/tessdata_best の jpn_vert.traineddata を置く
VERT_DATA = ROOT / "manifestos" / "tessdata"
# 縦書きのページを含む文書(ページの画像を見て決めた)。横書き用と縦書き用の両方で読み、確信度の高い方を使う
VERTICAL = {"2025参_国民_詳細", "2026衆_国民_詳細"}
_CJK = r"　-ヿ㐀-鿿＀-￯"
_GAP = re.compile(rf"(?<=[{_CJK}0-9]) (?=[{_CJK}0-9])")


def pages(pdf: Path) -> int:
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"Pages:\s+(\d+)", out).group(1))


def is_image_pdf(pdf: Path) -> bool:
    txt = pdf.with_suffix(".txt")
    chars = len(re.sub(r"\s", "", txt.read_text("utf-8", "ignore"))) if txt.exists() else 0
    return chars < pages(pdf) * MIN_CHARS_PER_PAGE


def tidy(s: str) -> str:
    """tesseract は日本語の文字や数字の間に空白を入れるので、詰める(英単語の間の空白は残す)。"""
    lines = []
    for line in s.splitlines():
        prev = None
        while prev != line:
            prev, line = line, _GAP.sub("", line)
        lines.append(line.rstrip())
    return "\n".join(lines)


def confidence(tsv: str) -> float:
    """tesseract の tsv から、文字数で重みづけた確信度の平均(0〜100)。何も読めていなければ 0。"""
    total = weight = 0.0
    for row in csv.DictReader(tsv.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE):
        n = len((row["text"] or "").strip())
        if float(row["conf"]) >= 0 and n:
            total += float(row["conf"]) * n
            weight += n
    return total / weight if weight else 0.0


def read_image(img: Path, lang: str) -> tuple[float, str]:
    out = img.with_name(f"out_{lang}")
    extra = ["--tessdata-dir", str(VERT_DATA)] if lang == "jpn_vert" else []
    subprocess.run(["tesseract", str(img), str(out), "-l", lang, *extra, "--psm", "3",
                    "-c", "tessedit_create_txt=1", "-c", "tessedit_create_tsv=1"],
                   capture_output=True, check=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"})
    return (confidence(Path(f"{out}.tsv").read_text("utf-8")), Path(f"{out}.txt").read_text("utf-8"))


def ocr_page(args: tuple[Path, int]) -> str:
    pdf, i = args
    cache = CACHE / pdf.stem / f"{i:03d}.txt"
    if cache.exists():
        return cache.read_text("utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / "p"
        subprocess.run(["pdftoppm", "-r", "300", "-gray", "-png", "-f", str(i), "-l", str(i), "-singlefile",
                        str(pdf), str(img)], check=True)
        langs = ["jpn", "jpn_vert"] if pdf.stem in VERTICAL else ["jpn"]
        out = max((read_image(img.with_suffix(".png"), lang) for lang in langs), key=lambda r: r[0])[1]
    text = tidy(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(text, "utf-8")
    return text


def ocr(pdf: Path, pool: ProcessPoolExecutor) -> str:
    n = pages(pdf)
    texts = list(pool.map(ocr_page, [(pdf, i) for i in range(1, n + 1)]))
    return "\n\n".join(texts)


if __name__ == "__main__":
    targets = [p for p in sorted(RAW.glob("*.pdf")) if is_image_pdf(p)]
    done = {r["file"] for r in csv.DictReader(open(LOG, encoding="utf-8"))} if LOG.exists() else set()
    with ProcessPoolExecutor(WORKERS) as pool:
        for pdf in targets:
            if pdf.name in done:
                continue
            text = ocr(pdf, pool)
            pdf.with_suffix(".txt").write_text(text, "utf-8")
            new = not LOG.exists()
            with open(LOG, "a", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["file", "pages", "chars"])
                w.writerow([pdf.name, pages(pdf), len(re.sub(r"\s", "", text))])
            print(pdf.name, pages(pdf), flush=True)
