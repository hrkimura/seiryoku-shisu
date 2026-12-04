"""県警・県の資料(PDF)から市区町村別の刑法犯認知件数を読み取る。

単位は市区町村(政令市は区を合計した市全体)。区の再編(浜松市 2024年など)の影響を避けるため。
県ごとに表の形が違うので、名前の照合は共通にし、数値の取り方だけ県ごとに変える。
"""
from __future__ import annotations

import re
import subprocess
import unicodedata
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "muni_crime"
SSDSE_A = ROOT.parent / "sanseito_geo" / "data" / "raw" / "SSDSE-A-2026.csv"
ZAIRYU_2021 = ROOT / "data" / "raw" / "zairyu" / "z2021.xlsx"
_NUM = re.compile(r"(?<![\d.])-?\d{1,3}(?:,\d{3})+(?![\d.])|(?<![\d.,])-?\d+(?![\d.,])")
ERA = {"平成": 1988, "令和": 2018}


def norm(s: str) -> str:
    s = re.sub(r"\s", "", unicodedata.normalize("NFKC", str(s)))
    return s.replace("ヶ", "ケ").replace("ヵ", "カ")


# 政令指定都市のコード。区のコードは市のコードより大きく、次の政令市より小さい
# (区が10以上ある市では、区のコードの末尾を0にしても市のコードにならない: 大阪市中央区 27128 → 大阪市 27100)
DESIGNATED = ["01100", "04100", "11100", "12100", "14100", "14130", "14150", "15100", "22100", "22130", "23100",
              "26100", "27100", "27140", "28100", "33100", "34100", "40100", "40130", "43100"]


def ward_city(code: str) -> str:
    return max(c for c in DESIGNATED if c[:2] == code[:2] and c <= code)


def municipalities() -> pd.DataFrame:
    """団体コード・名前の一覧。政令市の区は親の市のコードも持つ。"""
    z = pd.read_excel(ZAIRYU_2021, header=None, dtype=str).iloc[2:, :2].dropna()
    z.columns = ["code", "name"]
    z = z[z["code"].str.fullmatch(r"\d{5}") & ~z["code"].str.endswith("000")]
    a = pd.read_csv(SSDSE_A, encoding="cp932", header=None, dtype=str).iloc[3:, :4]
    a.columns = ["code", "pref_name", "name", "x"]
    a = a[["code", "name"]]
    a["code"] = a["code"].str[1:6] if a["code"].str.len().max() > 5 else a["code"]
    d = pd.concat([z, a]).drop_duplicates("code")
    d["name"] = d["name"].map(norm)
    d["pref"] = d["code"].str[:2].astype(int)
    d["city_code"] = d["code"]
    # 区のコード(政令市: xx1x1～xx1x9)は親の市(末尾0)にまとめる
    is_ward = d["name"].str.contains(r"^.+市.+区$") & d["code"].str[2].isin(["1"])
    d.loc[is_ward, "city_code"] = d.loc[is_ward, "code"].map(ward_city)
    d["ward"] = d["name"].where(~is_ward, d["name"].str.replace(r"^.+?市", "", regex=True))
    return d.reset_index(drop=True)


def pdf_text(path: Path) -> str:
    return subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True).stdout


class Matcher:
    """県内の名前→市のコード。区だけの名前は、直前に出た政令市(なければ県内唯一の政令市)の区とみなす。"""

    def __init__(self, pref: int):
        m = municipalities()
        m = m[m["pref"] == pref]
        self.city = {r["name"]: r["city_code"] for _, r in m.iterrows() if r["city_code"] == r["code"]}
        self.wards: dict[str, dict[str, str]] = {}
        for _, r in m[m["city_code"] != m["code"]].iterrows():
            self.wards.setdefault(r["city_code"], {})[r["ward"]] = r["city_code"]
            self.city.setdefault(r["name"], r["city_code"])  # 「浜松市中区」のような完全な名前
        self.designated = sorted(self.wards)
        self.context: str | None = self.designated[0] if len(self.designated) == 1 else None

    def match(self, name: str) -> str | None:
        name = norm(name)
        if name not in self.city and "郡" in name:
            name = name.split("郡", 1)[1]
        if name in self.city:
            code = self.city[name]
            if code in self.wards:
                self.context = code
            return code
        if name.endswith("区") and self.context and name in self.wards[self.context]:
            return self.context
        m = re.fullmatch(r"(.+?市)(.+区)", name)
        if m and self.city.get(m.group(1)) in self.wards:
            self.context = self.city[m.group(1)]
            return self.context
        return None


def rows_with_names(text: str, pref: int) -> list[tuple[str, list[int]]]:
    """行の先頭の名前(空白を除く)が県内の市区町村名なら、その後ろの数値の並びを返す。"""
    mt = Matcher(pref)
    out = []
    for line in text.splitlines():
        m = re.match(r"^\s*([^\d\-,()（）]+?)\s{1,}(-?[\d,]+.*)$", line)
        if not m:
            continue
        code = mt.match(m.group(1))
        if code is None:
            continue
        nums = [int(x.replace(",", "")) for x in _NUM.findall(m.group(2))]
        if nums:
            out.append((code, nums))
    return out


def city_totals(rows: list[tuple[str, list[int]]], col: int = 0, has_city_rows: bool = True) -> dict[str, int]:
    """市の合計行があればそれを、なければ区の行の和を使う。同じ市の行が複数あれば最初の行。"""
    first: dict[str, int] = {}
    sums: dict[str, int] = {}
    counts: dict[str, int] = {}
    for code, nums in rows:
        if len(nums) <= col:
            continue
        counts[code] = counts.get(code, 0) + 1
        first.setdefault(code, nums[col])
        sums[code] = sums.get(code, 0) + nums[col]
    out = {}
    for code in first:
        out[code] = first[code] if (has_city_rows or counts[code] == 1) else sums[code]
    return out


# ---- 県ごとの読み取り ----

def kanagawa(year: int) -> dict[str, int]:
    """1行1市区町村、最初の数が総数。政令市は市の合計行がある。"""
    return city_totals(rows_with_names(pdf_text(RAW / f"14_{year}.pdf"), 14), col=0, has_city_rows=True)


def saitama_2025() -> dict[int, dict[str, int]]:
    """令和7年と令和6年が並ぶ。さいたま市は区の行だけ。"""
    rows = rows_with_names(pdf_text(RAW / "11_2025.pdf"), 11)
    return {2025: city_totals(rows, 0, has_city_rows=False), 2024: city_totals(rows, 1, has_city_rows=False)}


def shizuoka(year: int) -> dict[str, int]:
    """冊子の「市区町別の認知件数」の順位表(順位 名前 件数 が1行に3組)。区は市にまとめる。"""
    text = pdf_text(RAW / f"22_{year}.pdf")
    mt = Matcher(22)
    out: dict[str, int] = {}
    seen: set[str] = set()
    for line in text.splitlines():
        for m in re.finditer(r"(\d{1,2})\s+([^\d\s][^\d]*?)\s+([\d,]{1,7})(?=\s|$)", line):
            name = norm(m.group(2))
            if name in seen:
                continue
            code = mt.match(name)
            if code is None:
                continue
            seen.add(name)
            out[code] = out.get(code, 0) + int(m.group(3).replace(",", ""))
    return out


def hokkaido(path_name: str) -> dict[int, dict[str, int]]:
    """1市町村につき5年分の行。名前は真ん中(3行目)の行にだけある。"""
    text = pdf_text(RAW / path_name)
    mt = Matcher(1)
    recs = []  # (名前のコード or None, 年, 総数)
    for line in text.splitlines():
        m = re.match(r"^\s*(\S.*?)?\s*(平成|令和)\s*([元\d０-９]+)年\s+([\d,]+)", line)
        if not m:
            continue
        y = norm(m.group(3))
        y = 1 if y == "元" else int(y)
        year = ERA[m.group(2)] + y
        code = mt.match(m.group(1)) if m.group(1) else None
        recs.append((code, year, int(m.group(4).replace(",", ""))))
    out: dict[int, dict[str, int]] = {}
    for i, (code, _, _) in enumerate(recs):
        if code is None or i < 2 or i + 2 >= len(recs):
            continue
        block = recs[i - 2:i + 3]
        years = [b[1] for b in block]
        if len(set(years)) != 5 or any(b[0] is not None for j, b in enumerate(block) if j != 2):
            continue
        for _, y, v in block:
            out.setdefault(y, {})
            out[y].setdefault(code, v)
    return out


def tokyo(year: int) -> dict[str, int]:
    """町丁別のCSV。「〇〇区計」「〇〇市計」の行が区市町村の合計。"""
    d = pd.read_csv(RAW / f"13_{year}.csv", encoding="cp932", dtype=str)
    mt = Matcher(13)
    out = {}
    for name, v in zip(d.iloc[:, 0], d.iloc[:, 1]):
        name = norm(name)
        if not name.endswith("計"):
            continue
        code = mt.match(name[:-1])
        if code is not None:
            out[code] = int(str(v).replace(",", ""))
    return out


def osaka(year: int) -> dict[str, int]:
    """1行1市区町村。政令市(大阪市・堺市)は「〇〇市計」の行を使い、区の行は読み飛ばす。"""
    text = pdf_text(RAW / f"27_{year}.pdf")
    mt = Matcher(27)
    out: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([^\d\-,()（）]+?)\s{1,}(-?[\d,]+.*)$", line)
        if not m:
            continue
        name = norm(m.group(1))
        is_total = name.endswith("計")
        if is_total:
            name = name[:-1]
        if name.endswith("区"):
            continue
        code = mt.city.get(name)
        if code is None or (code in mt.wards and not is_total):
            continue
        nums = [int(x.replace(",", "")) for x in _NUM.findall(m.group(2))]
        if nums:
            out.setdefault(code, nums[0])
    return out


def simple(pref: int, year: int, ext: str = "pdf") -> dict[str, int]:
    """1行1市町村で最初の数が総数の表(政令市なし、または市の合計行あり)。"""
    return city_totals(rows_with_names(pdf_text(RAW / f"{pref:02d}_{year}.{ext}"), pref), col=0, has_city_rows=True)


SIMPLE = {8: range(2016, 2026)}


def chiba(year: int) -> dict[str, int]:
    """千葉県統計年鑑の表(列2=市・郡の町村、列3=政令市の区、列5=総数)。政令市は市の行を使う。"""
    d = pd.read_excel(RAW / f"12_{year}.xlsx", header=None)
    mt = Matcher(12)
    out: dict[str, int] = {}
    for _, r in d.iterrows():
        name = r[2] if isinstance(r[2], str) else None
        if name is None:
            continue
        code = mt.match(name)
        v = pd.to_numeric(r[5], errors="coerce")
        if code is not None and not pd.isna(v):
            out.setdefault(code, int(v))
    return out


def collect() -> pd.DataFrame:
    rows = []
    for name in ("01_h28-r02.pdf", "01_r03-r07.pdf"):
        for y, d in hokkaido(name).items():
            rows += [(1, y, c, v) for c, v in d.items()]
    for y in range(2013, 2026):
        if (RAW / f"14_{y}.pdf").exists():
            rows += [(14, y, c, v) for c, v in kanagawa(y).items()]
    for y in range(2019, 2026):
        if (RAW / f"22_{y}.pdf").exists():
            rows += [(22, y, c, v) for c, v in shizuoka(y).items()]
    for y in range(2017, 2026):
        if (RAW / f"13_{y}.csv").exists():
            rows += [(13, y, c, v) for c, v in tokyo(y).items()]
    for y in range(2016, 2026):
        if (RAW / f"27_{y}.pdf").exists():
            rows += [(27, y, c, v) for c, v in osaka(y).items()]
    for y in (2019, 2023):
        if (RAW / f"12_{y}.xlsx").exists():
            rows += [(12, y, c, v) for c, v in chiba(y).items()]
    for pref, years in SIMPLE.items():
        for y in years:
            if (RAW / f"{pref:02d}_{y}.pdf").exists():
                rows += [(pref, y, c, v) for c, v in simple(pref, y).items()]
    for y, d in saitama_2025().items():
        rows += [(11, y, c, v) for c, v in d.items()]
    return pd.DataFrame(rows, columns=["pref", "year", "code", "crimes"])


if __name__ == "__main__":
    d = collect()
    d.to_csv(ROOT / "output" / "muni_crime.csv", index=False)
    print(d.groupby(["pref", "year"]).agg(n=("code", "size"), total=("crimes", "sum")).to_string())
