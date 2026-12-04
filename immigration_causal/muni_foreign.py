"""在留外国人統計の市区町村別の表(各年12月末、2014〜2025年)を、市区町村コード×年の人数にそろえる(PLAN.md の 4-2)。

単位は muni_crime と同じ市区町村(政令市は市全体)。年によって表の形が違う。
- 2014〜2018年: 1列目に都道府県、2列目に市・郡、3列目に政令市の区・郡の町村。政令市と郡の行の総数は式
- 2019年: 2列目に市町村、3列目に区。政令市の行に市全体の数がある
- 2020年: 縦長。市区町村の名前は「阿寒郡鶴居村」「札幌市（総数）」の形
- 2021〜2023年: 市区町村コードつき
- 2024・2025年: 明細のピボット表。政令市は区ごとの行だけ
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import openpyxl
import pandas as pd

import muni_crime

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "zairyu_extra"
OUT = ROOT / "output" / "muni_foreign.csv"
PREFS = ["北海道", "青森", "岩手", "宮城", "秋田", "山形", "福島", "茨城", "栃木", "群馬", "埼玉", "千葉", "東京", "神奈川",
         "新潟", "富山", "石川", "福井", "山梨", "長野", "岐阜", "静岡", "愛知", "三重", "滋賀", "京都", "大阪", "兵庫", "奈良",
         "和歌山", "鳥取", "島根", "岡山", "広島", "山口", "徳島", "香川", "愛媛", "高知", "福岡", "佐賀", "長崎", "熊本", "大分",
         "宮崎", "鹿児島", "沖縄"]
# 2014年以降に名前が変わった市町村(町→市など)。キーは古い名前
RENAMED = {"富谷町": "富谷市", "那珂川町": "那珂川市", "篠山市": "丹波篠山市", "大網白里町": "大網白里市",
           "白岡町": "白岡市", "滝沢村": "滝沢市", "長久手町": "長久手市", "野々市町": "野々市市",
           "宮若市": "宮若市", "八幡浜市": "八幡浜市", "上九一色村": "上九一色村"}


def pref_of(s) -> int | None:
    s = muni_crime.norm(s) if isinstance(s, str) else ""
    s = re.sub(r"[都道府県]$", "", s) if s != "北海道" else s
    return PREFS.index(s) + 1 if s in PREFS else None


def num(v) -> int | None:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


class Names:
    """(都道府県, 名前) → 市区町村コード(政令市は市のコード)。"""

    def __init__(self, m: pd.DataFrame | None = None):
        m = muni_crime.municipalities() if m is None else m
        self.code = {(p, n): c for p, n, c in zip(m["pref"], m["name"], m["city_code"])}

    def __call__(self, pref: int, name: str) -> str | None:
        n = muni_crime.norm(name)
        n = re.sub(r"[（(](総数)[）)]$", "", n)
        n = re.sub(r"[（(](.+区)[）)]$", r"\1", n)
        for cand in (n, re.sub(r"^.+?郡", "", n), RENAMED.get(re.sub(r"^.+?郡", "", n), "")):
            if (pref, cand) in self.code:
                return self.code[(pref, cand)]
        return None


def rows(path: Path) -> list[tuple]:
    wb = openpyxl.load_workbook(path, read_only=True)
    ws = next(w for w in wb.worksheets if w.title != "注意事項")
    return list(ws.iter_rows(values_only=True))


def parse_2014(rs: list[tuple], names: Names) -> dict[str, int]:
    """政令市・郡の行の総数は、式の年と数値の年がある。区・町村の行があればそちらを足し、親の行は使わない。"""
    out: dict[str, int] = {}
    pref, parent, parent_n = None, None, None
    for r in rs[4:]:
        c0, c1, c2, n = r[0], r[1], r[2], num(r[3])
        if (p := pref_of(c0)) is not None:
            pref = p
        if pref is None:
            continue
        if isinstance(c1, str):
            if parent_n:
                out[parent_n[0]] = out.get(parent_n[0], 0) + parent_n[1]
            parent, parent_n = muni_crime.norm(c1), None
            if n is not None and (code := names(pref, parent)):
                parent_n = (code, n)
        elif isinstance(c2, str):
            parent_n = None
            child = muni_crime.norm(c2)
            name = parent + child if parent and parent.endswith("市") else child
            if n is not None and (code := names(pref, name)):
                out[code] = out.get(code, 0) + n
    if parent_n:
        out[parent_n[0]] = out.get(parent_n[0], 0) + parent_n[1]
    return out


def parse_2019(rs: list[tuple], names: Names) -> dict[str, int]:
    out: dict[str, int] = {}
    pref = None
    for r in rs:
        c1, n = r[1], num(r[3])
        if not isinstance(c1, str) or n is None:
            continue
        if (p := pref_of(c1)) is not None and muni_crime.norm(c1) == muni_crime.norm(r[2] or ""):
            pref = p
            continue
        if pref and (code := names(pref, c1)):
            out[code] = out.get(code, 0) + n
    return out


def parse_2020(rs: list[tuple], names: Names) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rs:
        if r[3] != "総数" or num(r[4]) is None or r[2] == "総数":
            continue
        name = muni_crime.norm(r[2])
        if re.search(r"[（(].+区[）)]$", name):
            continue
        p = pref_of(r[1])
        if p and (code := names(p, name)):
            out[code] = out.get(code, 0) + num(r[4])
    return out


def is_ward(code: str) -> bool:
    """政令市の区(コードの3桁目が1。東京の特別区は区そのものが単位なので除く)。"""
    return code[2] == "1" and code[:2] != "13" and code not in muni_crime.DESIGNATED


def parse_coded(rs: list[tuple], code_col: int, n_col: int) -> dict[str, int]:
    """コードつきの表。政令市は区の行を市のコードに足し、市全体の行は使わない(両方ある年の二重計上を防ぐ)。"""
    out: dict[str, int] = {}
    for r in rs:
        code, n = r[code_col], num(r[n_col])
        if not (isinstance(code, str) and re.fullmatch(r"\d{5}", code)) or n is None:
            continue
        if code.endswith("000") or code in muni_crime.DESIGNATED or code == "13100":
            continue
        code = muni_crime.ward_city(code) if is_ward(code) else code
        out[code] = out.get(code, 0) + n
    return out


def load_year(year: int, names: Names) -> dict[str, int]:
    rs = rows(RAW / f"muni_{year}.xlsx")
    if year <= 2018:
        return parse_2014(rs, names)
    if year == 2019:
        return parse_2019(rs, names)
    if year == 2020:
        return parse_2020(rs, names)
    if year <= 2022:
        return parse_coded(rs, 0, 2)
    if year == 2023:
        return parse_coded(rs, 1, 3)
    return parse_coded(rs, 0, 4 if year >= 2025 else 3)


def build(years=range(2014, 2026)) -> pd.DataFrame:
    names = Names()
    frames = [pd.DataFrame({"code": list(d), "year": y, "foreign": list(d.values())})
              for y in years for d in [load_year(y, names)]]
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    d = build()
    OUT.parent.mkdir(exist_ok=True)
    d.to_csv(OUT, index=False)
    print(d.groupby("year").agg(n=("code", "size"), total=("foreign", "sum")).to_string(), file=sys.stderr)
