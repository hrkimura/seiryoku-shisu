"""国勢調査の昼夜間人口(従業地・通学地集計 第1-1表)から、都道府県・市区町村の夜間人口・昼間人口・比率を取り出す。"""
from __future__ import annotations

import sys
from pathlib import Path

import openpyxl
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "census"
NIGHT, DAY, RATIO = 5, 17, 24


def extract(path: Path) -> pd.DataFrame:
    """男女・年齢とも総数の行だけ。地域名は「13101_千代田区」の形。"""
    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = []
    for r in ws.iter_rows(min_row=11, values_only=True):
        if r[3] != "0_総数" or r[4] != "00_総数" or not isinstance(r[2], str):
            continue
        code, name = r[2].split("_", 1)
        rows.append({"code": code, "name": name, "night": r[NIGHT], "day": r[DAY], "ratio": r[RATIO]})
    d = pd.DataFrame(rows)
    # 秘匿などの記号は欠損にする
    for c in ("night", "day", "ratio"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    return d


if __name__ == "__main__":
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2020
    d = extract(RAW / f"daynight_{year}.xlsx")
    d.to_csv(ROOT / "output" / f"daynight_{year}.csv", index=False)
    print(len(d), d[d.code.str.endswith("000")].head(3).to_string(), file=sys.stderr)
