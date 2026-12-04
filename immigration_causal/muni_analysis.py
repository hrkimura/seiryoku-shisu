"""市区町村の長期差分(2019→2025): 外国人住民の割合の変化と刑法犯認知件数。PLAN.md の 3。"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import muni_crime
import panel
from estimate import ols, tsls

ROOT = Path(__file__).resolve().parent
SANSEI = ROOT.parent / "sanseito_geo"
sys.path.insert(0, str(SANSEI))
import foreign as sg_foreign  # noqa: E402
import units as sg_units  # noqa: E402

COMMON = ["中国", "台湾", "韓国・朝鮮", "フィリピン", "ブラジル", "ベトナム", "米国"]
Y0, Y1 = 2019, 2025


def juki_city(path: Path) -> pd.DataFrame:
    """住基の市区町村別の表 → 市(政令市は市全体)の5桁コードと人口。郡の行と区の行は除く。"""
    d = pd.read_excel(path, header=None, dtype={0: str})
    d = d[d[0].astype(str).str.fullmatch(r"\d{6}")].iloc[:, [0, 2, 5]]
    d.columns = ["code6", "name", "pop"]
    d = d[d["name"].notna()].copy()
    d["name"] = d["name"].map(sg_units.norm)
    d = d[~d["name"].str.endswith("郡") & ~d["name"].str.contains(r"市.+区$")]
    d["code"] = d["code6"].str[:5]
    d["pop"] = pd.to_numeric(d["pop"], errors="coerce")
    return d[["code", "name", "pop"]]


def city_code_of_ward(code5: str, name: str) -> str:
    return muni_crime.ward_city(code5) if re.search(r"市.+区$", name) else code5


def base_2015() -> pd.DataFrame:
    """2015年6月末の国籍別の人数を市単位(政令市は区を合計)にまとめる。"""
    juki = sg_units.load_juki(SANSEI / "data" / "raw" / "juki" / "2022_total.xlsx")
    b = sg_foreign.base_2015(SANSEI / "data" / "raw" / "zairyu" / "2015_06.xlsx", juki)
    b = b.merge(juki[["pref", "name", "code"]], on=["pref", "name"])
    b["city"] = [city_code_of_ward(c[:5], n) for c, n in zip(b["code"], b["name"])]
    b["その他"] = b["総数"] - b[COMMON].sum(axis=1)
    return b.groupby("city")[COMMON + ["その他", "総数"]].sum()


def national_growth(y1: int = Y1) -> pd.Series:
    """国籍ごとの全国の増加(2019年末→2025年末)÷ 2015年末の人数。"""
    f = panel.foreign_panel().groupby("year")[panel.ALL + ["total"]].sum()
    f["その他"] = f["total"] - f[COMMON].sum(axis=1)
    return (f.loc[y1, COMMON + ["その他"]] - f.loc[Y0, COMMON + ["その他"]]) / f.loc[2015, COMMON + ["その他"]]


def build(crime: pd.DataFrame, y1: int = Y1) -> pd.DataFrame:
    raw = ROOT / "data" / "raw" / "juki"
    t0, f0 = juki_city(raw / "2020_total.xls"), juki_city(raw / "2020_foreign.xls")
    t1, f1 = juki_city(raw / f"{y1 + 1}_total.xlsx"), juki_city(raw / f"{y1 + 1}_foreign.xlsx")
    d = (t0.rename(columns={"pop": "pop0"}).merge(f0[["code", "pop"]].rename(columns={"pop": "for0"}), on="code")
         .merge(t1[["code", "pop"]].rename(columns={"pop": "pop1"}), on="code")
         .merge(f1[["code", "pop"]].rename(columns={"pop": "for1"}), on="code"))
    base = base_2015()
    g = national_growth(y1)
    d["pred_dfor"] = d["code"].map((base[g.index] * g).sum(axis=1))
    c = crime.pivot_table(index="code", columns="year", values="crimes")
    d = d.merge(c[[Y0, y1]].rename(columns={Y0: "c0", y1: "c1"}), left_on="code", right_index=True)
    d["pref"] = d["code"].str[:2].astype(int)
    d = d[(d["c0"] > 0) & (d["c1"] > 0)].dropna(subset=["pred_dfor"]).copy()
    d["fs0"] = 100 * d["for0"] / d["pop0"]
    d["dfs"] = 100 * d["for1"] / d["pop1"] - d["fs0"]
    d["pred_dfs"] = 100 * d["pred_dfor"] / d["pop0"]
    d["lr0"] = np.log(d["c0"] / d["pop0"])
    d["dlr"] = np.log(d["c1"] / d["pop1"]) - d["lr0"]
    d["lpop0"] = np.log(d["pop0"])
    return d.reset_index(drop=True)


def run(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(unit=d["code"], w=d["pop0"])
    specs = {
        "主(県FE+初期の犯罪率・人口・外国人割合)": dict(controls=["lr0", "lpop0", "fs0"], fe=["pref"]),
        "初期の犯罪率なし": dict(controls=["lpop0", "fs0"], fe=["pref"]),
        "人口の重み": dict(controls=["lr0", "lpop0", "fs0"], fe=["pref"], weight="w"),
    }
    rows = []
    for name, kw in specs.items():
        for m, fit in (("最小二乗", ols(d, "dlr", "dfs", cluster="unit", **kw)),
                       ("操作変数", tsls(d, "dlr", "dfs", "pred_dfs", cluster="unit", **kw))):
            rows.append({"spec": name, "method": m, "coef": fit.coef, "lo": fit.ci[0], "hi": fit.ci[1],
                         "n": fit.n, "F": fit.first_stage_f})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    crime = pd.read_csv(ROOT / "output" / "muni_crime.csv", dtype={"code": str})
    d = build(crime)
    d.to_csv(ROOT / "output" / "muni_panel.csv", index=False)
    print(d.groupby("pref").agg(n=("code", "size"), dfs=("dfs", "mean"), dlr=("dlr", "mean")).round(3))
    r = run(d)
    r.to_csv(ROOT / "output" / "muni_results.csv", index=False)
    d23 = build(crime, 2023)
    print(d23.groupby("pref").size().to_dict())
    r23 = run(d23)
    r23.to_csv(ROOT / "output" / "muni_results_2023.csv", index=False)
    print("2019→2023(千葉を含む)")
    print(r23.round(4).to_string(index=False))
    pd.set_option("display.width", 200)
    print(r.round(4).to_string(index=False))
