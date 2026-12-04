"""探索: 県の比較で増えた窃盗は、県の中のどこで増えたか(2019→2025、市区町村)。

予想と判断の基準は計算の前に REPORT.md に書いた(「増えた窃盗は県の中のどこか」の節)。
窃盗の内訳がある資料: 東京(町丁別CSV)・神奈川(窃盗犯 手口別 市区町村別)は手口まで、北海道は窃盗犯の総数だけ。
"""
from __future__ import annotations

import re
import subprocess

import pandas as pd

import crime_analysis as ca
import muni_analysis as ma
import muni_crime as mc
import muni_hetero as mh
from estimate import ols

TYPES = ["theft", "侵入盗", "乗り物盗", "万引き", "その他の非侵入盗"]
# 北海道の表は数字が右寄せで、空欄(0件)の列は何も印字されない。列は数字の右端の位置(pt)で決まる
HK_TOTAL_X, HK_THEFT_X = (144, 151), (296, 304)
HK_ROW_TOL = 3.0
_WORD = re.compile(r'xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="[\d.]+">([^<]*)<')
_YEAR = re.compile(r"(平成|令和)([元\d０-９]+)年")


def hk_rows(bbox_html: str) -> list[tuple[str | None, int, int | None, int | None]]:
    """pdftotext -bbox の出力 → (名前, 年, 刑法犯の総数, 窃盗犯) の行。名前は左端の列にある行だけ。"""
    out = []
    for page in bbox_html.split("<page ")[1:]:
        words = [(float(x0), float(y0), float(x1), w) for x0, y0, x1, w in _WORD.findall(page)]
        # 名前の語は同じ行の数字より1〜2ptずれて置かれている(行の間隔は約10pt)
        for _, yy, _, year in sorted((w for w in words if _YEAR.fullmatch(w[3])), key=lambda w: w[1]):
            ws = sorted((x0, x1, w) for x0, y0, x1, w in words if abs(y0 - yy) < HK_ROW_TOL)
            era, n = _YEAR.fullmatch(year).groups()
            n = mc.norm(n)
            yr = mc.ERA[era] + (1 if n == "元" else int(n))
            name = "".join(w for x0, x1, w in ws if x0 < 80 and not _YEAR.fullmatch(w)) or None

            def col(lo_hi):
                v = [w for _, x1, w in ws if lo_hi[0] <= x1 <= lo_hi[1] and re.fullmatch(r"[\d,]+", w)]
                return int(v[0].replace(",", "")) if v else None
            out.append((name, yr, col(HK_TOTAL_X), col(HK_THEFT_X)))
    return out


def hokkaido_theft(rows: list[tuple[str | None, int, int | None, int | None]]) -> dict[int, dict[str, int]]:
    """1市町村につき5年分の行で、名前は真ん中の行にだけある。総数が印字された行の空欄の窃盗は0件。"""
    mt = mc.Matcher(1)
    recs = [(mt.match(n) if n else None, y, t, th) for n, y, t, th in rows]
    out: dict[int, dict[str, int]] = {}
    for i, (code, _, _, _) in enumerate(recs):
        if code is None or i < 2 or i + 2 >= len(recs):
            continue
        block = recs[i - 2:i + 3]
        if len({b[1] for b in block}) != 5 or any(b[0] is not None for j, b in enumerate(block) if j != 2):
            continue
        for _, y, t, th in block:
            if t is not None:
                out.setdefault(y, {}).setdefault(code, th or 0)
    return out


def tokyo_types(d: pd.DataFrame) -> pd.DataFrame:
    """町丁別CSV → 区市町村の手口別の件数(「〇〇計」の行)。"""
    mt = mc.Matcher(13)
    rows = []
    for _, r in d.iterrows():
        name = mc.norm(r["市区町丁"])
        if not name.endswith("計"):
            continue
        code = mt.match(name[:-1])
        if code is None:
            continue
        v = {k: int(str(r[k]).replace(",", "") or 0) for k in d.columns[1:]}
        ride = v["非侵入窃盗自動車盗"] + v["非侵入窃盗オートバイ盗"] + v["非侵入窃盗自転車盗"]
        rows.append({"code": code, "theft": v["侵入窃盗計"] + v["非侵入窃盗計"], "侵入盗": v["侵入窃盗計"], "乗り物盗": ride,
                     "万引き": v["非侵入窃盗万引き"], "その他の非侵入盗": v["非侵入窃盗計"] - ride - v["非侵入窃盗万引き"]})
    return pd.DataFrame(rows).drop_duplicates("code")


# 神奈川の表の列: 総数, 侵入盗計(6手口), 乗り物盗計(3手口), 非侵入盗計, 車上ねらい, 部品ねらい, 万引き, ひったくり, すり, 自販機ねらい, その他
KN_COLS = 20


def kanagawa_types(text: str) -> pd.DataFrame:
    """「窃盗犯 手口別 市区町村別」の表 → 市区町村の手口別の件数。政令市は市の行を使う。"""
    mt = mc.Matcher(14)
    rows, on = [], False
    for line in text.splitlines():
        if "手口別" in line:
            on = True
            continue
        if not on:
            continue
        m = re.match(r"^\s*([^\d\-,()（）]+?)\s{2,}([\d,\-\s]+)$", line)
        if not m:
            continue
        code = mt.match(m.group(1))
        nums = [0 if x == "-" else int(x.replace(",", "")) for x in m.group(2).split()]
        if code is None or len(nums) != KN_COLS:
            continue
        rows.append({"code": code, "theft": nums[0], "侵入盗": nums[1], "乗り物盗": nums[8], "万引き": nums[15],
                     "その他の非侵入盗": nums[12] - nums[15]})
    return pd.DataFrame(rows).drop_duplicates("code")


def collect(years=(ma.Y0, ma.Y1)) -> pd.DataFrame:
    """pref, year, code と TYPES の列(北海道は theft だけ)。刑法犯の総数は muni_crime.csv から足す。"""
    parts = []
    for y in years:
        t = tokyo_types(pd.read_csv(mc.RAW / f"13_{y}.csv", encoding="cp932", dtype=str).fillna("0"))
        k = kanagawa_types(mc.pdf_text(mc.RAW / f"14_{y}.pdf"))
        parts += [t.assign(pref=13, year=y), k.assign(pref=14, year=y)]
    for name in ("01_h28-r02.pdf", "01_r03-r07.pdf"):
        html = subprocess.run(["pdftotext", "-bbox", str(mc.RAW / name), "-"], capture_output=True, text=True,
                              check=True).stdout
        for y, dct in hokkaido_theft(hk_rows(html)).items():
            if y in years:
                parts.append(pd.DataFrame({"code": list(dct), "theft": list(dct.values()), "pref": 1, "year": y}))
    return pd.concat(parts, ignore_index=True).drop_duplicates(["code", "year"])


def panel_for(counts: pd.DataFrame, kind: str) -> pd.DataFrame:
    c = counts.dropna(subset=[kind])[["pref", "year", "code", kind]].rename(columns={kind: "crimes"})
    return ma.build(c)


def main_fit(m: pd.DataFrame) -> dict:
    t = m.assign(unit=m["code"])
    f = ols(t, "dlr", "dfs", mh.CONTROLS, fe=["pref"], cluster="unit")
    return {"係数": f.coef, "下": f.ci[0], "上": f.ci[1], "n": f.n}


def run(counts: pd.DataFrame, total: pd.DataFrame, feats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, inter = [], []
    theft_codes = set(counts.dropna(subset=["theft"])["code"])
    tot = ma.build(total[total["code"].isin(theft_codes)])
    rows.append({"確認": "1", "結果": "刑法犯の総数(同じ町)", **main_fit(tot)})
    for kind in TYPES:
        m = panel_for(counts, kind)
        if kind == "theft":
            rows.append({"確認": "1", "結果": "窃盗", **main_fit(m)})
            for p in sorted(m["pref"].unique()):
                t = m[m["pref"] == p].assign(unit=lambda x: x["code"])
                f = ols(t, "dlr", "dfs", mh.CONTROLS, fe=[], cluster="unit")
                rows.append({"確認": "1(県ごと)", "結果": f"窃盗 県{p}", "係数": f.coef, "下": f.ci[0], "上": f.ci[1], "n": f.n})
            m2 = m[m["pref"].isin([13, 14])]
            rows.append({"確認": "2", "結果": "窃盗(東京・神奈川)", **main_fit(m2)})
        else:
            rows.append({"確認": "2", "結果": kind, **main_fit(m)})
        if kind in ("theft", "万引き"):
            mm = mh.add_features(m, feats)
            for mod in ("daynight", "retail"):
                inter.append({"結果": kind, **mh.interaction(mm, mod)})
    return pd.DataFrame(rows), pd.DataFrame(inter)


if __name__ == "__main__":
    counts = collect()
    counts.to_csv(ca.OUT / "muni_theft_counts.csv", index=False)
    print(counts.groupby(["pref", "year"]).agg(n=("code", "size"), theft=("theft", "sum")).to_string())
    total = pd.read_csv(ca.OUT / "muni_crime.csv", dtype={"code": str})
    ssdse = pd.read_csv(mh.SSDSE_A, encoding="cp932", skiprows=[1, 2], dtype={"SSDSE-A-2026": str})
    dn = pd.read_csv(ca.OUT / "daynight_2020.csv", dtype={"code": str})
    r, i = run(counts, total, mh.muni_features(ssdse, dn, ma.base_2015()))
    r.to_csv(ca.OUT / "muni_theft.csv", index=False)
    i.to_csv(ca.OUT / "muni_theft_inter.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.round(4).to_string(index=False))
    print(i.round(4).to_string(index=False))
