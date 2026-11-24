"""外国人の割合と経済(都道府県×年度、2014～2023年度)。PLAN.md の 2 の推定。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import crime_analysis as ca
import panel
from estimate import ols, tsls

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "kenmin"
FILES = {"rgdp": "soukatu2", "comp": "soukatu6", "pop_k": "soukatu9", "workers": "soukatu10", "employees": "soukatu11"}
OUTCOMES = {"gdp_pc": "1人あたり実質県内総生産", "gdp_pw": "就業者1人あたり実質県内総生産",
            "comp_pe": "雇用者1人あたり雇用者報酬", "gdp": "実質県内総生産(規模)"}
START = 2014


def read_soukatu(path: Path) -> pd.DataFrame:
    """県民経済計算の総括表(行=都道府県、列=年度)を縦長にする。"""
    d = pd.read_excel(path, header=None, dtype={0: str})
    yr_row = next(i for i in range(10) if (pd.to_numeric(d.iloc[i, 3:], errors="coerce") == 2011).any())
    years = pd.to_numeric(d.iloc[yr_row], errors="coerce")
    rows = d[d[0].astype(str).str.fullmatch(r"\d{2}")]
    assert len(rows) == 47, path
    out = []
    for _, r in rows.iterrows():
        for j, y in years.items():
            if not pd.isna(y) and 2000 < y < 2100:
                out.append((int(r[0]), int(y), float(r[j])))
    return pd.DataFrame(out, columns=["pref", "year", "v"])


def build() -> pd.DataFrame:
    k = None
    for name, f in FILES.items():
        x = read_soukatu(RAW / f"{f}.xlsx").rename(columns={"v": name})
        k = x if k is None else k.merge(x, on=["pref", "year"])
    f = panel.foreign_panel()[["pref", "year", "total"]].rename(columns={"total": "foreign"})
    ss = ca.shift_share(panel.foreign_panel())
    d = k.merge(f, on=["pref", "year"]).merge(ss, on=["pref", "year"])
    pop0 = d[d["year"] == 2012].set_index("pref")["pop_k"]
    # 総人口の表の単位は人。年度の中ほど(12月末)の外国人数で割合を測る
    d["fshare"] = 100 * d["foreign"] / d["pop_k"]
    d["pred_share"] = 100 * d["pred"] / d["pref"].map(pop0)
    d["gdp_pc"] = np.log(d["rgdp"] / d["pop_k"])
    d["gdp_pw"] = np.log(d["rgdp"] / d["workers"])
    d["comp_pe"] = np.log(d["comp"] / d["employees"])
    d["gdp"] = np.log(d["rgdp"])
    return d[d["year"] >= START].reset_index(drop=True)


def initial_by_year(d: pd.DataFrame, y: str) -> tuple[pd.DataFrame, list[str]]:
    d = d.copy()
    y0 = d[d["year"] == START].set_index("pref")[y]
    cols = []
    for t in sorted(d["year"].unique())[1:]:
        c = f"i0_{y}_{t}"
        d[c] = d["pref"].map(y0) * (d["year"] == t)
        cols.append(c)
    return d, cols


def run(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y, label in OUTCOMES.items():
        t, cols = initial_by_year(d, y)
        for spec, c in (("主(初期値×年度)", cols), ("統制なし", [])):
            for m, fit in (("最小二乗", ols(t, y, "fshare", c)), ("操作変数", tsls(t, y, "fshare", "pred_share", c))):
                rows.append({"outcome": label, "spec": spec, "method": m, "coef": fit.coef, "lo": fit.ci[0],
                             "hi": fit.ci[1], "se": fit.se, "n": fit.n, "F": fit.first_stage_f})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = build()
    d.to_csv(ca.OUT / "economy_panel.csv", index=False)
    r = run(d)
    r.to_csv(ca.OUT / "economy_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.groupby("year")[["rgdp", "pop_k", "foreign"]].sum().astype(int).to_string())
    print(r.round(4).to_string(index=False))
