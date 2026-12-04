"""周りの市区町村での外国人の増加と、その町の犯罪の変化(PLAN.md「周りの町での外国人の増加」、結果を見た後の探索)。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

import muni_analysis as ma
from estimate import ols, tsls

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
sys.path.insert(0, str(ROOT.parent / "sanseito_geo"))
import geo  # noqa: E402

RADII = (5.0, 10.0, 20.0)
CONTROLS = ["lr0", "lpop0", "fs0"]


def all_units() -> pd.DataFrame:
    """全国の市区町村(政令市は市全体)の2020年・2026年1月1日の人口と外国人、予想される外国人の増加。"""
    raw = ROOT / "data" / "raw" / "juki"
    t0, f0 = ma.juki_city(raw / "2020_total.xls"), ma.juki_city(raw / "2020_foreign.xls")
    t1, f1 = ma.juki_city(raw / "2026_total.xlsx"), ma.juki_city(raw / "2026_foreign.xlsx")
    d = (t0[["code", "pop"]].rename(columns={"pop": "pop0"})
         .merge(f0[["code", "pop"]].rename(columns={"pop": "for0"}), on="code")
         .merge(t1[["code", "pop"]].rename(columns={"pop": "pop1"}), on="code")
         .merge(f1[["code", "pop"]].rename(columns={"pop": "for1"}), on="code"))
    base = ma.base_2015()
    g = ma.national_growth()
    d["pred_dfor"] = d["code"].map((base[g.index] * g).sum(axis=1)).fillna(0.0)
    return d


def cross_km(lon1, lat1, lon2, lat2) -> np.ndarray:
    """行 = 1の地点、列 = 2の地点の距離(km)。"""
    a1, b1, a2, b2 = map(np.radians, (lon1, lat1, lon2, lat2))
    dlo = a1[:, None] - a2[None, :]
    dla = b1[:, None] - b2[None, :]
    h = np.sin(dla / 2) ** 2 + np.cos(b1[:, None]) * np.cos(b2[None, :]) * np.sin(dlo / 2) ** 2
    return 2 * geo.EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def neighbor_vars(target: pd.Series, units: pd.DataFrame, dist: np.ndarray, r: float) -> pd.DataFrame:
    """target の各市区町村について、半径 r km 以内の他の市区町村をまとめた外国人の割合の変化・水準・予想(%pt)。"""
    near = (dist <= r) & (target.to_numpy()[:, None] != units["code"].to_numpy()[None, :])
    s = lambda col: near @ units[col].to_numpy(float)
    p0, p1 = s("pop0"), s("pop1")
    with np.errstate(invalid="ignore", divide="ignore"):
        lvl = np.where(p0 > 0, 100 * s("for0") / p0, np.nan)
        out = pd.DataFrame({"nb_fs0": lvl,
                            "nb_dfs": np.where(p1 > 0, 100 * s("for1") / p1, np.nan) - lvl,
                            "nb_pred": np.where(p0 > 0, 100 * s("pred_dfor") / p0, np.nan),
                            "nb_n": near.sum(axis=1)})
    return out


def locate(codes: pd.Series) -> pd.DataFrame:
    office = geo.offices(sorted(geo.RAW.glob("p05/*.zip")))
    loc = [geo.unit_location(c, office) for c in codes]
    return pd.DataFrame({"lon": [x[0] for x in loc], "lat": [x[1] for x in loc]})


def estimate(d: pd.DataFrame, r: float) -> list[dict]:
    rows = []
    t = d.dropna(subset=["nb_dfs"]).assign(unit=lambda x: x["code"])
    ctl = CONTROLS + ["dfs", "nb_fs0"]
    for method, fit in (("最小二乗", ols(t, "dlr", "nb_dfs", controls=ctl, fe=["pref"], cluster="unit")),
                        ("操作変数", tsls(t, "dlr", "nb_dfs", "nb_pred", controls=ctl, fe=["pref"], cluster="unit"))):
        rows.append({"radius_km": r, "term": "周りの外国人の割合の変化", "method": method, "coef": fit.coef,
                     "lo": fit.ci[0], "hi": fit.ci[1], "n": fit.n, "F": fit.first_stage_f})
    # 昼に人が集まる町(昼夜間人口比率 > 100)で、周りの増加の効き方が違うか
    t = t.dropna(subset=["day_hub"]).assign(nb_x_hub=lambda x: x["nb_dfs"] * x["day_hub"])
    fit = ols(t, "dlr", "nb_x_hub", controls=ctl + ["nb_dfs", "day_hub"], fe=["pref"], cluster="unit")
    rows.append({"radius_km": r, "term": "周りの変化×昼に人が集まる町", "method": "最小二乗", "coef": fit.coef,
                 "lo": fit.ci[0], "hi": fit.ci[1], "n": fit.n, "F": np.nan})
    return rows


def build(crime: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    d = ma.build(crime)
    units = all_units()
    lu = locate(units["code"])
    keep = lu["lon"].notna().to_numpy()
    units, lu = units[keep].reset_index(drop=True), lu[keep].reset_index(drop=True)
    ld = locate(d["code"])
    d = pd.concat([d.reset_index(drop=True), ld], axis=1).dropna(subset=["lon"]).reset_index(drop=True)
    dist = cross_km(d["lon"].to_numpy(), d["lat"].to_numpy(), lu["lon"].to_numpy(), lu["lat"].to_numpy())
    dn = pd.read_csv(OUT / "daynight_2020.csv", dtype={"code": str}).set_index("code")["ratio"]
    d["day_hub"] = (d["code"].map(dn) > 100).astype(float).where(d["code"].map(dn).notna())
    return d, units, dist


if __name__ == "__main__":
    crime = pd.read_csv(OUT / "muni_crime.csv", dtype={"code": str})
    d, units, dist = build(crime)
    rows = []
    for r in RADII:
        dr = pd.concat([d, neighbor_vars(d["code"], units, dist, r)], axis=1)
        rows += estimate(dr, r)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "neighbor.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"市区町村 {len(d)}、昼に人が集まる町 {int(d['day_hub'].sum())}", file=sys.stderr)
    print(out.round(4).to_string(index=False), file=sys.stderr)
