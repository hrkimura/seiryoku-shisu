"""在留外国人統計の明細表(2023年12月末以降、1行=国籍×在留資格×性別×年齢×都道府県)を、
都道府県×国籍×在留資格×性別×年齢(1歳刻み)に集計して CSV にする。"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import openpyxl
import pandas as pd

RAW = Path(__file__).resolve().parent / "data" / "raw" / "zairyu"


def extract(src: Path, dest: Path) -> None:
    wb = openpyxl.load_workbook(src, read_only=True)
    ws = wb.worksheets[1]
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    i = {h: k for k, h in enumerate(header)}
    keys = ["都道府県", "国籍・地域", "在留資格", "性別", "年齢"]
    c: Counter = Counter()
    for r in rows:
        if r[0] is None:
            continue
        c[tuple(r[i[k]] for k in keys)] += r[i["在留外国人数"]]
    out = pd.DataFrame([(*k, v) for k, v in c.items()], columns=keys + ["人数"])
    out.to_csv(dest, index=False)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        extract(RAW / f"{name}.xlsx", RAW / f"{name}_detail.csv")
