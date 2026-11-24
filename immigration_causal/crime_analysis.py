"""外国人の割合と刑法犯の認知件数(都道府県×年、2014～2025年)。PLAN.md の 1 の推定。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import crime
import panel
from estimate import ols, tsls

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
BASE = 2012


def shift_share(f: pd.DataFrame, base: int = BASE) -> pd.DataFrame:
    """基準年の都道府県×国籍の人数を、その国籍の自県以外での伸びで膨らませた予測人数(各年12月末)。"""
    long = f.melt(id_vars=["pref", "year"], value_vars=panel.ALL, var_name="g", value_name="n")
    nat = long.groupby(["year", "g"])["n"].sum().rename("nat")
    long = long.join(nat, on=["year", "g"])
    long["rest"] = long["nat"] - long["n"]
    b = long[long["year"] == base].set_index(["pref", "g"])[["n", "rest"]].rename(columns={"n": "n0", "rest": "rest0"})
    long = long.join(b, on=["pref", "g"])
    long["pred"] = long["n0"] * long["rest"] / long["rest0"]
    return long.groupby(["pref", "year"])["pred"].sum().reset_index()


def build() -> pd.DataFrame:
    f = panel.foreign_panel()
    pop = panel.population()
    ss = shift_share(f)
    d = f[["pref", "year", "total"]].rename(columns={"total": "foreign"}).merge(ss, on=["pref", "year"])
    d = d.sort_values(["pref", "year"])
    # 犯罪は1～12月の件数なので、前年12月末と当年12月末の平均で外国人数を測る
    for c in ("foreign", "pred"):
        d[c + "_avg"] = (d[c] + d.groupby("pref")[c].shift(1)) / 2
    d = d.merge(pop, on=["pref", "year"]).merge(crime.load_all(), on=["pref", "year"])
    pop0 = d.groupby("pref")["pop"].transform(lambda s: s.iloc[0])
    d["fshare"] = 100 * d["foreign_avg"] / d["pop"]
    d["pred_share"] = 100 * d["pred_avg"] / pop0
    d["log_for"] = np.log(d["foreign_avg"])
    d["log_pred"] = np.log(d["pred_avg"])
    d["log_pop"] = np.log(d["pop"])
    for k in ("total", "theft", "nontheft"):
        d[f"y_{k}"] = np.log(d[k] / d["pop"] * 1e5)
        d[f"log_{k}"] = np.log(d[k])
    return d[d["year"] >= 2014].reset_index(drop=True)


def _row(spec, outcome, method, fit):
    return {"spec": spec, "outcome": outcome, "method": method, "coef": fit.coef, "lo": fit.ci[0],
            "hi": fit.ci[1], "se": fit.se, "n": fit.n, "F": fit.first_stage_f}


def run(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    outcomes = ["total", "theft", "nontheft"]
    nocovid = d[~d["year"].isin([2020, 2021, 2022])]
    d = d.assign(w=d["pop"])
    for k in outcomes:
        y = f"y_{k}"
        rows.append(_row("主(割合1pt)", k, "最小二乗", ols(d, y, "fshare")))
        rows.append(_row("主(割合1pt)", k, "操作変数", tsls(d, y, "fshare", "pred_share")))
        rows.append(_row("人口の重み", k, "最小二乗", ols(d, y, "fshare", weight="w")))
        rows.append(_row("人口の重み", k, "操作変数", tsls(d, y, "fshare", "pred_share", weight="w")))
        rows.append(_row("2020-22年を除く", k, "最小二乗", ols(nocovid, y, "fshare")))
        rows.append(_row("2020-22年を除く", k, "操作変数", tsls(nocovid, y, "fshare", "pred_share")))
        lk = f"log_{k}"
        rows.append(_row("弾力性(log-log, RR式)", k, "最小二乗", ols(d, lk, "log_for", ["log_pop"])))
        rows.append(_row("弾力性(log-log, RR式)", k, "操作変数", tsls(d, lk, "log_for", "log_pred", ["log_pop"])))
    rows += long_difference(d)
    return pd.DataFrame(rows)


def long_difference(d: pd.DataFrame, a: int = 2014, b: int = 2025) -> list[dict]:
    """2014→2025年の長期差分(47都道府県の横断面)。"""
    w = d.set_index(["pref", "year"])
    cols = ["fshare", "pred_share"] + [f"y_{k}" for k in ("total", "theft", "nontheft")]
    dd = (w.xs(b, level="year")[cols] - w.xs(a, level="year")[cols]).reset_index()
    rows = []
    for k in ("total", "theft", "nontheft"):
        rows.append(_row(f"長期差分{a}→{b}", k, "最小二乗", ols(dd, f"y_{k}", "fshare", fe=[])))
        rows.append(_row(f"長期差分{a}→{b}", k, "操作変数", tsls(dd, f"y_{k}", "fshare", "pred_share", fe=[])))
    return rows


if __name__ == "__main__":
    d = build()
    d.to_csv(OUT / "crime_panel.csv", index=False)
    r = run(d)
    r.to_csv(OUT / "crime_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.round(4).to_string(index=False))
