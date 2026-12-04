"""参政党の比例の得票率の伸び(2022→2025年)と、外国人の犯罪・犯罪全体(PLAN.md「参政党の伸びと、外国人の犯罪」、探索)。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import crime
import muni_crime
import muni_foreign
from estimate import ols

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
UNITS = ROOT.parent / "sanseito_geo" / "output" / "units.csv"
MUNI_CTRL = ["elderly", "manuf", "secondary", "unemp", "log_density", "d_fshare"]


def pref_votes(units: pd.DataFrame) -> pd.DataFrame:
    """都道府県の参政党の得票率(2022・2025年)と伸び(pt)、外国人の割合の変化、高齢者の割合(人口の重みつき平均)。"""
    g = units.groupby("pref")
    d = pd.DataFrame({"share22": 100 * g["votes22"].sum() / g["valid22"].sum(),
                      "share25": 100 * g["votes25"].sum() / g["valid25"].sum(),
                      "d_fshare": 100 * (g["for25"].sum() / g["pop25"].sum() - g["for22"].sum() / g["pop22"].sum()),
                      "elderly": (units["elderly"] * units["pop22"]).groupby(units["pref"]).sum() / g["pop22"].sum()})
    d["d_share"] = d["share25"] - d["share22"]
    return d.reset_index()


def pref_crime(panel: pd.DataFrame, arrests: pd.DataFrame) -> pd.DataFrame:
    """来日外国人の検挙人員(人口10万人あたり)の2022〜2024年平均と2021→2024年の変化、刑法犯の log の変化。"""
    p = panel.set_index(["pref", "year"])
    a = arrests.set_index(["pref", "year"])["fpersons"]
    rate = (a / p["pop"] * 1e5).dropna()
    r = rate.unstack("year")
    tot = p["y_total"].unstack("year")
    return pd.DataFrame({"farrest": r[[2022, 2023, 2024]].mean(axis=1),
                         "d_farrest": r[2024] - r[2021],
                         "d_crime": tot[2024] - tot[2021]}).reset_index()


def pref_run(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for x in ("farrest", "d_farrest", "d_crime"):
        for spec, ctl in [("統制なし", []), ("+外国人の割合の変化・高齢者", ["d_fshare", "elderly"])]:
            f = ols(d.assign(unit=d["pref"]), "d_share", x, controls=ctl, fe=[], cluster="unit")
            rows.append({"level": "都道府県", "x": x, "spec": spec, "coef": f.coef, "lo": f.ci[0], "hi": f.ci[1],
                         "sd_x": d[x].std(), "n": f.n})
    return pd.DataFrame(rows)


def city_units(units: pd.DataFrame) -> pd.DataFrame:
    """前回の記事の単位を市区町村(政令市は市全体)にまとめる。得票と人口は足し、統制は人口の重みつき平均。"""
    u = units.copy()
    u["city"] = [muni_crime.ward_city(c.split("+")[0]) if muni_foreign.is_ward(c.split("+")[0]) else c.split("+")[0]
                 for c in u["codes"]]
    sums = u.groupby("city")[["votes22", "valid22", "votes25", "valid25", "pop22", "for22", "pop25", "for25"]].sum()
    w = u["pop22"]
    means = (u[MUNI_CTRL[:-1]].mul(w, axis=0)).groupby(u["city"]).sum().div(w.groupby(u["city"]).sum(), axis=0)
    d = sums.join(means)
    d["d_share"] = 100 * (d["votes25"] / d["valid25"] - d["votes22"] / d["valid22"])
    d["d_fshare"] = 100 * (d["for25"] / d["pop25"] - d["for22"] / d["pop22"])
    return d.reset_index().rename(columns={"city": "code"})


def muni_run(units: pd.DataFrame, crime_m: pd.DataFrame) -> pd.DataFrame:
    c = crime_m[crime_m["crimes"] > 0].pivot_table(index="code", columns="year", values="crimes")
    c = c[[2019, 2024]].dropna()
    d = city_units(units).merge(np.log(c[2024] / c[2019]).rename("d_lcrime"), left_on="code", right_index=True)
    d["pref"] = d["code"].str[:2].astype(int)
    rows = []
    for spec, ctl in [("県の固定効果のみ", []), ("+前回の記事の統制", MUNI_CTRL)]:
        f = ols(d.assign(unit=d["code"]), "d_share", "d_lcrime", controls=ctl, fe=["pref"], cluster="unit")
        rows.append({"level": "市区町村", "x": "d_lcrime", "spec": spec, "coef": f.coef, "lo": f.ci[0], "hi": f.ci[1],
                     "sd_x": d["d_lcrime"].std(), "n": f.n})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    units = pd.read_csv(UNITS, dtype={"codes": str})
    panel = pd.read_csv(OUT / "crime_panel.csv")
    d = pref_votes(units).merge(pref_crime(panel, crime.foreign_arrests()), on="pref")
    r = pd.concat([pref_run(d), muni_run(units, pd.read_csv(OUT / "muni_crime.csv", dtype={"code": str}))], ignore_index=True)
    r["per_sd"] = r["coef"] * r["sd_x"]
    r.to_csv(OUT / "sanseito_crime.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"参政党の伸び(都道府県): 平均 {d['d_share'].mean():.2f}pt、SD {d['d_share'].std():.2f}", file=sys.stderr)
    print(r.round(4).to_string(index=False), file=sys.stderr)
