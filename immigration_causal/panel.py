"""都道府県×年のパネル(2012～2025年)を作る: 在留外国人(国籍の区分別、各年12月末)と総人口(各年10月1日)。

在留外国人は年によって表の形が違う。
- 2012～2020年: 第4表 都道府県別 国籍・地域別(全ての国籍が列にある)
- 2021・2022年: 第3表 市区町村別 国籍・地域別(主な国籍だけ。都道府県の行を使う)。朝鮮は「その他」に含まれる
- 2023年以降: 明細表(extract_zairyu_detail.py で集計したもの)
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd

from crime import PREF_CODE, PREFS

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
GROUPS = ["中国", "台湾", "韓国・朝鮮", "ベトナム", "フィリピン", "ブラジル", "ネパール", "インドネシア", "米国", "タイ"]
OTHER = "その他"
ALL = GROUPS + [OTHER]
YEARS = range(2012, 2026)


def _n(s) -> str:
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", str(s)))


def pref_code(name) -> int | None:
    s = _n(name)
    s = re.sub(r"^\d+[:：]", "", s)
    if s in PREF_CODE:
        return PREF_CODE[s]
    return PREF_CODE.get(re.sub(r"[都府県]$", "", s))


def _group_of(nat: str) -> str | None:
    """国籍名を区分にまとめる。韓国と朝鮮は2012～2014年の表で分かれていないので、全年で合わせる。"""
    nat = _n(nat)
    nat = re.sub(r"^[\d_]+[:：]", "", nat)
    nat = re.sub(r"^\d*[^\d]*?\d+(?=\D)", "", nat) if re.match(r"^\d", nat) else nat
    nat = nat.strip("()（）")
    if nat in ("韓国", "朝鮮", "韓国・朝鮮"):
        return "韓国・朝鮮"
    if nat in GROUPS:
        return nat
    return None


def _wide_table4(path: Path) -> pd.DataFrame:
    d = pd.read_excel(path, header=None)
    hdr = next(i for i in range(10) if "総数" in [_n(v) for v in d.iloc[i].values])
    cols = [_n(v) for v in d.iloc[hdr].values]
    rows = []
    for i in range(hdr + 1, len(d)):
        names = [v for v in d.iloc[i].values[:2] if isinstance(v, str)]
        code = pref_code(names[0]) if names else None
        if code is None:
            continue
        rec = {"pref": code, "total": float(d.iloc[i, cols.index("総数")])}
        for g in GROUPS:
            idx = [k for k, c in enumerate(cols) if _group_of(c) == g]
            rec[g] = float(sum(pd.to_numeric(d.iloc[i, idx], errors="coerce").fillna(0)))
        rows.append(rec)
    out = pd.DataFrame(rows)
    assert len(out) == 47, path
    return out


def _wide_table3(path: Path) -> pd.DataFrame:
    d = pd.read_excel(path, header=None, dtype={0: str})
    cols = [_n(v) for v in d.iloc[1].values]
    rows = []
    for i in range(2, len(d)):
        code = _n(d.iloc[i, 0])
        if not re.fullmatch(r"\d{2}000", code):
            continue
        rec = {"pref": int(code[:2]), "total": float(d.iloc[i, 2])}
        for g in GROUPS:
            idx = [k for k, c in enumerate(cols) if _group_of(c) == g]
            rec[g] = float(sum(pd.to_numeric(d.iloc[i, idx], errors="coerce").fillna(0)))
        rows.append(rec)
    out = pd.DataFrame(rows)
    assert len(out) == 47, path
    return out


def detail_groups(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path)
    d["pref"] = d["都道府県"].map(pref_code)
    d = d.dropna(subset=["pref"])
    d["g"] = d["国籍・地域"].map(_group_of)
    tot = d.groupby("pref")["人数"].sum().rename("total")
    by = d.dropna(subset=["g"]).pivot_table(index="pref", columns="g", values="人数", aggfunc="sum").reindex(columns=GROUPS)
    by["朝鮮"] = d[d["国籍・地域"].map(lambda s: _n(s).rstrip(")）").endswith("朝鮮"))].groupby("pref")["人数"].sum()
    out = by.join(tot).fillna(0).reset_index()
    out["pref"] = out["pref"].astype(int)
    return out


def foreign_panel() -> pd.DataFrame:
    """都道府県×年×国籍の区分の在留外国人数(12月末)。"""
    frames = {}
    for y in range(2012, 2021):
        frames[y] = _wide_table4(RAW / "zairyu" / f"z{y}.xlsx")
    for y in (2021, 2022):
        frames[y] = _wide_table3(RAW / "zairyu" / f"z{y}.xlsx")
    det = {y: detail_groups(RAW / "zairyu" / f"p{y}_detail.csv") for y in (2023, 2024, 2025)}
    # 2021・2022年は朝鮮が「その他」にある。2020年(第4表の朝鮮の列)と2023年の間を直線で埋めて韓国・朝鮮へ移す
    ch20 = _korea_dprk_2020()
    ch23 = det[2023].set_index("pref")["朝鮮"]
    for y, w in ((2021, 1 / 3), (2022, 2 / 3)):
        f = frames[y].set_index("pref")
        f["韓国・朝鮮"] += (1 - w) * ch20 + w * ch23
        frames[y] = f.reset_index()
    for y in det:
        frames[y] = det[y].drop(columns="朝鮮")
    long = []
    for y, f in frames.items():
        f = f.copy()
        f[OTHER] = f["total"] - f[GROUPS].sum(axis=1)
        f["year"] = y
        long.append(f[["pref", "year", "total"] + ALL])
    return pd.concat(long, ignore_index=True)


def _korea_dprk_2020() -> pd.Series:
    d = pd.read_excel(RAW / "zairyu" / "z2020.xlsx", header=None)
    hdr = next(i for i in range(10) if "総数" in [_n(v) for v in d.iloc[i].values])
    j = [_n(v) for v in d.iloc[hdr].values].index("朝鮮")
    s = {}
    for i in range(hdr + 1, len(d)):
        names = [v for v in d.iloc[i].values[:2] if isinstance(v, str)]
        c = pref_code(names[0]) if names else None
        if c:
            s[c] = float(d.iloc[i, j])
    return pd.Series(s)


def population() -> pd.DataFrame:
    """総人口(人、10月1日)。2012～2023年は SSDSE-B、2024・2025年は人口推計(千人単位)。"""
    b = pd.read_csv(RAW / "SSDSE-B-2026.csv", encoding="cp932", skiprows=[1])
    b = pd.DataFrame({"pref": b["Code"].str[1:3].astype(int), "year": b["SSDSE-B-2026"].astype(int),
                      "pop": b["A1101"].astype(float), "pop65": b["A1303"].astype(float)})
    d24 = pd.read_excel(RAW / "pop" / "p2024.xlsx", header=None)
    r = d24[(d24[9] == "総人口") & (d24[12] == "男女計")]
    r = r[r[10].astype(str).str.fullmatch(r"\d{2}000") & (r[10] != "00000")]
    p24 = pd.DataFrame({"pref": r[10].str[:2].astype(int), "year": 2024, "pop": r[15].astype(float) * 1000})
    d25 = pd.read_excel(RAW / "pop" / "p2025.xlsx", header=None)
    rows = []
    for i in range(len(d25)):
        v = d25.iloc[i].tolist()
        k = [j for j, x in enumerate(v) if isinstance(x, str) and re.fullmatch(r"\d{2}", x.strip())]
        if k and len(rows) < 47:
            # 都道府県コードの後、名前・英語名の次に来る最初の数値が総数
            tot = next(x for x in v[k[0] + 1:] if isinstance(x, (int, float)) and not pd.isna(x))
            rows.append({"pref": int(v[k[0]]), "year": 2025, "pop": float(tot) * 1000})
    p25 = pd.DataFrame(rows)
    assert len(p24) == 47 and len(p25) == 47
    return pd.concat([b, p24, p25], ignore_index=True)


if __name__ == "__main__":
    f = foreign_panel()
    f.to_csv(ROOT / "output" / "foreign_pref_year.csv", index=False)
    print(f.groupby("year")[["total"] + ALL].sum().round(-2).astype(int).to_string())
    p = population()
    print(p.groupby("year")["pop"].sum())
