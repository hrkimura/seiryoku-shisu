"""結果を見た後に立てた仮説の確認: 外国人の割合が上がったときの窃盗の増え方は、人口の少ない地域ほど大きいか。

予想と基準は計算の前に REPORT.md に書いた(「人口の少ない県で窃盗が増えたか」の節)。
- A: 県、外国人の割合×人口(標準化)の交差項。A2 は×2014年の外国人の割合も同時に入れる
- B: 期間を分けた A
- C: 市区町村(2019→2025、最小二乗)の交差項
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import crime_analysis as ca
from estimate import ols
from lag_check import iv_multi

KINDS = ("total", "theft", "nontheft")


def pref_fixed() -> pd.DataFrame:
    """県ごとに固定の量: 可住地面積(SSDSE-E-2026、2024年度、ha)と昼夜間人口比率(2020年国勢調査)。"""
    e = pd.read_csv(ca.ROOT / "data" / "raw" / "SSDSE-E-2026.csv", encoding="cp932", skiprows=[1, 2])
    e = e[e["SSDSE-E-2026"].str.match(r"R\d{2}000") & (e["SSDSE-E-2026"] != "R00000")]
    out = pd.DataFrame({"pref": e["SSDSE-E-2026"].str[1:3].astype(int), "habitable": e["B1103"].astype(float)})
    dn = pd.read_csv(ca.OUT / "daynight_2020.csv", dtype={"code": str})
    dn = dn[dn["code"].str.endswith("000") & (dn["code"] != "00000")]
    return out.merge(pd.DataFrame({"pref": dn["code"].str[:2].astype(int), "daynight": dn["ratio"]}), on="pref")


def std(s: pd.Series) -> pd.Series:
    return (s - s.mean()) / s.std()


def base_controls(d: pd.DataFrame, k: str, base: int) -> tuple[pd.DataFrame, list[str]]:
    """始めの年の犯罪率×年のダミー(始めの年は基準なので作らない)。"""
    y0 = d[d["year"] == base].set_index("pref")[f"y_{k}"]
    cols = {}
    for t in sorted(d["year"].unique()):
        if t != base:
            cols[f"b_{k}_{t}"] = d["pref"].map(y0) * (d["year"] == t)
    return pd.concat([d, pd.DataFrame(cols, index=d.index)], axis=1), list(cols)


def add_moderators(d: pd.DataFrame, base: int, fixed: pd.DataFrame | None = None) -> pd.DataFrame:
    """始めの年の人口の対数と外国人の割合(と、あれば密度・昼夜間人口比率)を、県の間で標準化して交差項を作る。"""
    d = d.copy()
    b = d[d["year"] == base].set_index("pref")
    mods = [("pop", np.log(b["pop"])), ("fs0", b["fshare"])]
    if fixed is not None:
        f = fixed.set_index("pref")
        mods += [("dens", np.log(b["pop"] / f["habitable"])), ("daynight", f["daynight"])]
    for name, s in mods:
        m = d["pref"].map(std(s))
        d[f"fx_{name}"] = d["fshare"] * m
        d[f"zx_{name}"] = d["pred_share"] * m
    return d


def pref_row(d: pd.DataFrame, k: str, mods: list[str], base: int) -> dict:
    t, c = base_controls(d, k, base)
    fit = iv_multi(t, f"y_{k}", ["fshare"] + [f"fx_{m}" for m in mods], ["pred_share"] + [f"zx_{m}" for m in mods], c)
    se = np.sqrt(np.diag(fit["v"]))
    row = {"結果": k, "主効果": fit["b"][0], "主効果_下": fit["b"][0] - 1.96 * se[0], "主効果_上": fit["b"][0] + 1.96 * se[0]}
    for j, m in enumerate(mods, start=1):
        row[f"×{m}"] = fit["b"][j]
        row[f"×{m}_下"] = fit["b"][j] - 1.96 * se[j]
        row[f"×{m}_上"] = fit["b"][j] + 1.96 * se[j]
    row["n"] = fit["n"]
    return row


def run_pref(d: pd.DataFrame, fixed: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    extra = [] if fixed is None else [("A3: 2014〜2025、×密度", 2014, 2025, ["dens"]),
                                      ("A4: 2014〜2025、×密度と×外国人の割合", 2014, 2025, ["dens", "fs0"]),
                                      ("A5: 2014〜2025、×昼夜間人口比率", 2014, 2025, ["daynight"]),
                                      ("B': 2014〜2019、×外国人の割合", 2014, 2019, ["fs0"]),
                                      ("B': 2019〜2025、×外国人の割合", 2019, 2025, ["fs0"])]
    for label, a, b, mods in (("A: 2014〜2025、×人口", 2014, 2025, ["pop"]),
                              ("A2: 2014〜2025、×人口と×外国人の割合", 2014, 2025, ["pop", "fs0"]),
                              ("B: 2014〜2019、×人口", 2014, 2019, ["pop"]),
                              ("B: 2019〜2025、×人口", 2019, 2025, ["pop"]), *extra):
        t = add_moderators(d[d["year"].between(a, b)].reset_index(drop=True), a, fixed)
        for k in KINDS:
            rows.append({"式": label, **pref_row(t, k, mods, a)})
    return pd.DataFrame(rows)


def run_muni(m: pd.DataFrame) -> pd.DataFrame:
    """8節の主な式に、外国人の割合の変化×(人口、または2020年の外国人の割合、標準化)を足す。"""
    m = m.assign(unit=m["code"])
    kw = dict(fe=["pref"], cluster="unit")
    rows = []
    for label, name, col in (("C: 市区町村 2019→2025、×人口(最小二乗)", "pop", "lpop0"),
                             ("C': 市区町村 2019→2025、×外国人の割合(最小二乗)", "fs0", "fs0")):
        m["inter"] = m["dfs"] * std(m[col])
        inter = ols(m, "dlr", "inter", ["dfs", "lr0", "lpop0", "fs0"], **kw)
        main = ols(m, "dlr", "dfs", ["inter", "lr0", "lpop0", "fs0"], **kw)
        rows.append({"式": label, "結果": "total", "主効果": main.coef, "主効果_下": main.ci[0], "主効果_上": main.ci[1],
                     f"×{name}": inter.coef, f"×{name}_下": inter.ci[0], f"×{name}_上": inter.ci[1], "n": inter.n})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = pd.read_csv(ca.OUT / "crime_panel.csv")
    m = pd.read_csv(ca.OUT / "muni_panel.csv", dtype={"code": str})
    r = pd.concat([run_pref(d, pref_fixed()), run_muni(m)], ignore_index=True)
    r.to_csv(ca.OUT / "heterogeneity.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.round(3).to_string(index=False))
