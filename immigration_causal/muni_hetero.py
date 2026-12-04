"""探索: 同じ県の中の市区町村どうしで、外国人の増加と犯罪の関係が大きい町と小さい町に違いはあるか。

計画は結果を見る前に REPORT.md に書いた(「同じ県の中の市区町村どうしで…」の節)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import crime_analysis as ca
import muni_analysis as ma
from estimate import ols
from heterogeneity import std

SSDSE_A = ca.ROOT.parent / "sanseito_geo" / "data" / "raw" / "SSDSE-A-2026.csv"
CONTROLS = ["lr0", "lpop0", "fs0"]
MODS = {"dens": "人口密度(log)", "daynight": "昼夜間人口比率", "manu": "製造業の従業者の割合",
        "retail": "卸売・小売業の従業者の割合", "viet": "外国人に占めるベトナム人の割合(2015)",
        "lpop0": "人口(log)", "fs0": "外国人の割合(2020)"}


def muni_features(ssdse: pd.DataFrame, daynight: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """市区町村コード(5桁)ごとの可住地面積・産業の割合・昼夜間人口比率・ベトナム人の割合。"""
    s = ssdse[ssdse["SSDSE-A-2026"].str.match(r"R\d{5}$")].copy()
    s["code"] = s["SSDSE-A-2026"].str[1:]
    emp = s["C2208"].astype(float)
    f = pd.DataFrame({"code": s["code"], "habitable": s["B1103"].astype(float),
                      "manu": s["C220837"].astype(float) / emp, "retail": s["C220841"].astype(float) / emp})
    f = f.merge(daynight[["code", "ratio"]].rename(columns={"ratio": "daynight"}), on="code", how="left")
    viet = (base["ベトナム"] / base["総数"]).rename("viet")
    return f.merge(viet, left_on="code", right_index=True, how="left")


def add_features(m: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    m = m.merge(feats, on="code", how="left")
    m["dens"] = np.log(m["pop0"] / m["habitable"])
    return m


def interaction(m: pd.DataFrame, mod: str) -> dict:
    t = m.dropna(subset=[mod]).assign(unit=lambda x: x["code"]).reset_index(drop=True)
    t["z"] = std(t[mod])
    t["inter"] = t["dfs"] * t["z"]
    ctrl = CONTROLS + ([] if mod in CONTROLS else ["z"])
    kw = dict(fe=["pref"], cluster="unit")
    i = ols(t, "dlr", "inter", ["dfs"] + ctrl, **kw)
    b = ols(t, "dlr", "dfs", ["inter"] + ctrl, **kw)
    return {"調整変数": MODS[mod], "交差項": i.coef, "下": i.ci[0], "上": i.ci[1],
            "平均での効果": b.coef, "n": i.n}


def by_pref(m: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p, t in m.groupby("pref"):
        t = t.assign(unit=t["code"]).reset_index(drop=True)
        f = ols(t, "dlr", "dfs", CONTROLS, fe=[], cluster="unit")
        rows.append({"県": int(p), "係数": f.coef, "下": f.ci[0], "上": f.ci[1], "n": f.n,
                     "外国人の割合の変化の平均": t["dfs"].mean(), "2020年の外国人の割合の平均": t["fs0"].mean()})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    m = pd.read_csv(ca.OUT / "muni_panel.csv", dtype={"code": str})
    ssdse = pd.read_csv(SSDSE_A, encoding="cp932", skiprows=[1, 2], dtype={"SSDSE-A-2026": str})
    dn = pd.read_csv(ca.OUT / "daynight_2020.csv", dtype={"code": str})
    m = add_features(m, muni_features(ssdse, dn, ma.base_2015()))
    print("欠損:", m[list(MODS)].isna().sum().to_dict())
    r = pd.DataFrame([interaction(m, k) for k in MODS])
    p = by_pref(m)
    r.to_csv(ca.OUT / "muni_hetero.csv", index=False)
    p.to_csv(ca.OUT / "muni_by_pref.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.round(4).to_string(index=False))
    print(p.round(3).to_string(index=False))
