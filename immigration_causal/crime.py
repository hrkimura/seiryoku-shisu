"""警察庁「犯罪統計資料」(各年1～12月の確定値)から、都道府県別の刑法犯と窃盗犯の認知件数を取り出す。

各年の資料には当年と前年の値が並ぶ。2015～2019年はPDF、2020年以降はCSVしかない。
どちらも第3表(刑法犯総数)・第4表(窃盗犯総数)の行は下の ROWS の順に並ぶ。
北海道は方面別、他は管区の小計の行が混ざるので、順番で読んでから小計の行を捨てる。
"""
from __future__ import annotations

import csv
import io
import re
import subprocess
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent / "data" / "raw" / "crime"

PREFS = ["北海道", "青森", "岩手", "宮城", "秋田", "山形", "福島", "茨城", "栃木", "群馬", "埼玉", "千葉",
         "東京", "神奈川", "新潟", "富山", "石川", "福井", "山梨", "長野", "岐阜", "静岡", "愛知", "三重",
         "滋賀", "京都", "大阪", "兵庫", "奈良", "和歌山", "鳥取", "島根", "岡山", "広島", "山口", "徳島",
         "香川", "愛媛", "高知", "福岡", "佐賀", "長崎", "熊本", "大分", "宮崎", "鹿児島", "沖縄"]
PREF_CODE = {p: i + 1 for i, p in enumerate(PREFS)}

_HOKKAIDO_AREAS = ["札幌", "函館", "旭川", "釧路", "北見"]
ROWS = (["総数", "北海道"] + _HOKKAIDO_AREAS
        + ["東北計", "青森", "岩手", "宮城", "秋田", "山形", "福島", "東京"]
        + ["関東計", "茨城", "栃木", "群馬", "埼玉", "千葉", "神奈川", "新潟", "山梨", "長野", "静岡"]
        + ["中部計", "富山", "石川", "福井", "岐阜", "愛知", "三重"]
        + ["近畿計", "滋賀", "京都", "大阪", "兵庫", "奈良", "和歌山"]
        + ["中国計", "鳥取", "島根", "岡山", "広島", "山口"]
        + ["四国計", "徳島", "香川", "愛媛", "高知"]
        + ["九州計", "福岡", "佐賀", "長崎", "熊本", "大分", "宮崎", "鹿児島", "沖縄"])
REGIONS = {"東北計": ["青森", "岩手", "宮城", "秋田", "山形", "福島"],
           "関東計": ["茨城", "栃木", "群馬", "埼玉", "千葉", "神奈川", "新潟", "山梨", "長野", "静岡"],
           "中部計": ["富山", "石川", "福井", "岐阜", "愛知", "三重"],
           "近畿計": ["滋賀", "京都", "大阪", "兵庫", "奈良", "和歌山"],
           "中国計": ["鳥取", "島根", "岡山", "広島", "山口"],
           "四国計": ["徳島", "香川", "愛媛", "高知"],
           "九州計": ["福岡", "佐賀", "長崎", "熊本", "大分", "宮崎", "鹿児島", "沖縄"]}
_NUM = re.compile(r"-?[\d,]+")
_TOKEN = re.compile(r"^-?[\d,]+(?:\.\d+)?$")
# 第3表・第4表の列: 認知件数(当年, 前年)と検挙件数(当年, 前年)。PDF は数字だけを数えた順、CSV は列の位置
PDF_COLS = {"recognized": (0, 1), "cleared": (4, 5)}
CSV_COLS = {"recognized": (2, 3), "cleared": (6, 7)}


def _to_int(s: str) -> int:
    return int(s.replace(",", "").strip())


def check_rows(vals: dict[str, int]) -> None:
    """小計と内訳が合うかを確かめる。合わなければ行の読み違い。"""
    if sum(vals[a] for a in _HOKKAIDO_AREAS) != vals["北海道"]:
        raise ValueError("北海道の方面の和が合わない")
    for r, members in REGIONS.items():
        if sum(vals[m] for m in members) != vals[r]:
            raise ValueError(f"{r}の和が合わない")
    if sum(vals[p] for p in PREFS) != vals["総数"]:
        raise ValueError("都道府県の和が総数と合わない")


def _blocks_from_pdf_text(text: str, field: str = "recognized") -> list[list[tuple[int, int]]]:
    """第3表・第4表の、各行の(当年, 前年)の認知件数を返す。目次の行は読み飛ばす。"""
    lines = text.splitlines()
    starts = [i for i, s in enumerate(lines) if re.search(r"第[３４]表\s*(刑法犯|窃盗犯)総数\s*都道府県別", s)
              and "…" not in s]
    blocks = []
    for st in starts[:2]:
        rows = []
        for s in lines[st + 1:]:
            nums = _NUM.findall(s)
            label = re.match(r"^\s*([^\d\-\s][^\d\-]*?)\s{2,}", s)
            if len(nums) >= 4 and label and _to_int(nums[0]) >= 0:
                if field == "recognized":
                    rows.append((_to_int(nums[0]), _to_int(nums[1])))
                else:
                    tok = [t for t in s.split() if _TOKEN.match(t)]
                    a, b = PDF_COLS[field]
                    rows.append((_to_int(tok[a]), _to_int(tok[b])))
            if len(rows) == len(ROWS):
                break
        blocks.append(rows)
    return blocks


def _blocks_from_csv_text(text: str, field: str = "recognized") -> list[list[tuple[int, int]]]:
    a, b = CSV_COLS[field]
    blocks, cur = [], None
    for r in csv.reader(io.StringIO(text)):
        if r and re.match(r"第[３４]表", r[0]):
            cur = []
            blocks.append(cur)
            continue
        if cur is None or len(cur) == len(ROWS) or len(r) < 4:
            continue
        if r[0].strip() and r[2].strip() and re.fullmatch(r"-?\d+", r[2].strip()):
            cur.append((int(r[a]), int(r[b])))
    return blocks[:2]


def parse(text: str, year: int, kind: str, field: str = "recognized") -> pd.DataFrame:
    blocks = _blocks_from_pdf_text(text, field) if kind == "pdf" else _blocks_from_csv_text(text, field)
    out = []
    for name, rows in zip(["total", "theft"], blocks):
        if len(rows) != len(ROWS):
            raise ValueError(f"{year} {name}: {len(rows)}行しか読めない")
        for k, yr in enumerate([year, year - 1]):
            vals = {lab: r[k] for lab, r in zip(ROWS, rows)}
            check_rows(vals)
            out += [(PREF_CODE[p], yr, name, vals[p]) for p in PREFS]
    return pd.DataFrame(out, columns=["pref", "year", "kind", "n"])


def load_all(field: str = "recognized") -> pd.DataFrame:
    """2014～2025年の都道府県×年の刑法犯・窃盗犯の認知件数(field="cleared" なら検挙件数)。新しい資料の値を優先。"""
    frames = []
    for y in range(2015, 2026):
        if y == 2024:
            text, kind = (RAW / "2024.csv").read_text(), "csv"
        elif y <= 2019:
            text = subprocess.run(["pdftotext", "-layout", str(RAW / f"raw_{y}"), "-"],
                                  capture_output=True, text=True, check=True).stdout
            kind = "pdf"
        else:
            text, kind = (RAW / f"raw_{y}").read_bytes().decode("cp932", errors="ignore"), "csv"
        d = parse(text, y, kind, field)
        d["src"] = y
        frames.append(d)
    d = pd.concat(frames).sort_values("src").drop_duplicates(["pref", "year", "kind"], keep="last")
    w = d.pivot_table(index=["pref", "year"], columns="kind", values="n").reset_index()
    w["nontheft"] = w["total"] - w["theft"]
    return w


if __name__ == "__main__":
    w = load_all()
    w.to_csv(Path(__file__).resolve().parent / "output" / "crime_pref_year.csv", index=False)
    print(w.groupby("year")[["total", "theft"]].sum())


def foreign_arrests() -> pd.DataFrame:
    """第13表: 来日外国人による刑法犯の検挙件数・検挙人員(都道府県別、2019～2025年、CSVの年のみ)。
    来日外国人は永住者・特別永住者・在日米軍関係者・在留資格不明者を除く外国人。"""
    out = []
    for y in range(2020, 2026):
        text = (RAW / "2024.csv").read_text() if y == 2024 else (RAW / f"raw_{y}").read_bytes().decode("cp932", errors="ignore")
        rows, on = [], False
        for r in csv.reader(io.StringIO(text)):
            if r and r[0].startswith("第１３表"):
                on = True
                continue
            if on and r and r[0].strip() and len(r) > 16 and re.fullmatch(r"-?\d+", r[10].strip() or "x"):
                rows.append((int(r[10]), int(r[11]), int(r[14]), int(r[15])))
            if len(rows) == len(ROWS):
                break
        if len(rows) != len(ROWS):
            raise ValueError(f"{y}: 第13表が{len(rows)}行")
        for k, yr in enumerate([y, y - 1]):
            vals = {lab: r[k] for lab, r in zip(ROWS, rows)}
            check_rows(vals)
            persons = {lab: r[2 + k] for lab, r in zip(ROWS, rows)}
            out += [(PREF_CODE[p], yr, vals[p], persons[p], y) for p in PREFS]
    d = pd.DataFrame(out, columns=["pref", "year", "fcases", "fpersons", "src"])
    return d.sort_values("src").drop_duplicates(["pref", "year"], keep="last").drop(columns="src")
