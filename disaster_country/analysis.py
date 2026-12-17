"""「災害大国」の物差しごとに、日本の順位を計算する。結果は output/results.json。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
EARTH_KM = 6371.0
EARTH_AREA = 4 * np.pi * EARTH_KM**2
MIN_POP = 1e6
DEATHS = "total_dead_all_disasters_yearly"
DAMAGE = "total_damages_per_gdp_all_disasters_yearly"


def rank_of(s: pd.Series, key: str) -> int:
    """大きい順の順位(同じ値は上の順位にそろえる)。"""
    return int(s.rank(ascending=False, method="min")[key])


def top_share(values, k: int) -> float:
    """大きい方からk個が合計に占める割合。"""
    v = np.sort(np.asarray(values, float))[::-1]
    return float(v[:k].sum() / v.sum())


def yearly_matrix(df: pd.DataFrame, col: str, years: range) -> pd.DataFrame:
    """国×年の表。EM-DATは基準を満たす災害がなかった年を載せないので、欠けた年は0とする。"""
    d = df[df["code"].str.len().eq(3) & df["year"].isin(years)]
    return d.pivot(index="code", columns="year", values=col).reindex(columns=list(years)).fillna(0.0)


def concentration(deaths: pd.DataFrame, pop: pd.Series, min_years: int = 10, min_total: float = 100) -> pd.DataFrame:
    ok = deaths[((deaths > 0).sum(axis=1) >= min_years) & (deaths.sum(axis=1) >= min_total)]
    ok = ok[ok.index.map(pop).to_numpy(float) >= MIN_POP]
    p = ok.index.map(pop).to_numpy(float)
    return pd.DataFrame({"top1": ok.apply(top_share, axis=1, k=1), "top2": ok.apply(top_share, axis=1, k=2),
                         "median_rate": ok.median(axis=1) / p * 1e6, "mean_rate": ok.mean(axis=1) / p * 1e6,
                         "peak_year": ok.idxmax(axis=1)})


def damage_tables(share: pd.DataFrame, gdp: pd.DataFrame, pop: pd.Series, min_gdp_years: float = 0.8) -> pd.DataFrame:
    """年平均の被害額(ドル)と、GDPに対する割合(%)。GDPの欠けが多い国は除く。"""
    g = gdp.reindex(index=share.index, columns=share.columns)
    ok = (g.notna().mean(axis=1) >= min_gdp_years) & (share.index.map(pop).to_numpy(float) >= MIN_POP)
    g, s = g[ok], share[ok]
    usd = (s * g / 100).where(g.notna())
    return pd.DataFrame({"usd": usd.mean(axis=1), "pct": usd.sum(axis=1) / g.sum(axis=1) * 100})


def without_own_peak(m: pd.DataFrame) -> pd.DataFrame:
    """各国の最大の年を空欄にした表。特定の年を全ての国から除くと、その年に大災害のあった国だけが有利になる。"""
    return m.mask(m.eq(m.max(axis=1), axis=0) & (m.eq(m.max(axis=1), axis=0).cumsum(axis=1) == 1))


def read_gcmt(text: str, min_mw: float = 6.0) -> pd.DataFrame:
    """GCMTのndk形式(1地震5行)を読む。Mwは地震モーメント(dyn·cm)から計算する。"""
    t = text.splitlines()
    rows = []
    for i in range(0, len(t) - 4, 5):
        moment = float(t[i + 4][49:56]) * 10.0 ** int(t[i + 3][:2])
        mw = round(2 / 3 * (np.log10(moment) - 16.1), 1)
        if mw >= min_mw:
            rows.append((int(t[i][5:9]), float(t[i][27:33]), float(t[i][34:41]), mw))
    return pd.DataFrame(rows, columns=["year", "latitude", "longitude", "mag"])


def to_xyz(lon, lat) -> np.ndarray:
    lo, la = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])


def chord(km: float) -> float:
    """球面上の距離kmに当たる、単位球の弦の長さ。"""
    return 2 * np.sin(km / EARTH_KM / 2)


def sphere_points(n: int) -> tuple[np.ndarray, np.ndarray]:
    """球面をほぼ等面積に分けるn個の点(フィボナッチ格子)の経度と緯度。"""
    i = np.arange(n)
    lat = np.degrees(np.arcsin(1 - (2 * i + 1) / n))
    lon = (i * 180 * (3 - np.sqrt(5))) % 360 - 180
    return lon, lat


def inside(geometry: dict, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    polys = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    hit = np.zeros(len(lon), bool)
    for rings in polys:
        outer = np.asarray(rings[0], float)
        lo, hi = outer.min(axis=0), outer.max(axis=0)
        idx = np.flatnonzero((lon >= lo[0]) & (lon <= hi[0]) & (lat >= lo[1]) & (lat <= hi[1]))
        if not len(idx):
            continue
        pts = np.column_stack([lon[idx], lat[idx]])
        m = Polygon(outer).contains_points(pts)
        for hole in rings[1:]:
            m &= ~Polygon(np.asarray(hole, float)).contains_points(pts)
        hit[idx[m]] = True
    return hit


def land_points(features: list[dict], n: int) -> pd.DataFrame:
    lon, lat = sphere_points(n)
    parts = []
    for f in features:
        m = inside(f["geometry"], lon, lat)
        parts.append(pd.DataFrame({"code": f["properties"]["ADM0_A3"], "lon": lon[m], "lat": lat[m]}))
    return pd.concat(parts, ignore_index=True)


def quake_density(points: pd.DataFrame, quakes: pd.DataFrame, radius_km: float, years: float) -> pd.Series:
    """国土の平均的な地点で、半径radius_km以内に起きた地震の年平均の回数。"""
    tree = cKDTree(to_xyz(quakes["longitude"], quakes["latitude"]))
    n = tree.query_ball_point(to_xyz(points["lon"], points["lat"]), chord(radius_km), return_length=True)
    return pd.Series(n, index=points.index).groupby(points["code"]).mean() / years


def coast_points(geometry: dict) -> pd.DataFrame:
    """国境と海岸線の頂点。格子の間隔より小さい島は格子の点が乗らないので、距離の計算ではこれを足す。"""
    polys = [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    return pd.DataFrame([c[:2] for rings in polys for ring in rings for c in ring], columns=["lon", "lat"], dtype=float)


def share_near(points: pd.DataFrame, quakes: pd.DataFrame, km: float) -> float:
    """世界の地震のうち、pointsのどれかからkm以内で起きたものの割合。"""
    d, _ = cKDTree(to_xyz(points["lon"], points["lat"])).query(to_xyz(quakes["longitude"], quakes["latitude"]))
    return float((d <= chord(km)).mean())


def without_aftershocks(quakes: pd.DataFrame, days: float = 365) -> pd.DataFrame:
    """より大きい地震の後days日以内に近く(M8未満は100km、M8以上は300km)で起きた地震を除く、簡単な方法。"""
    t = pd.to_datetime(quakes["time"]).to_numpy("datetime64[s]").astype("int64") / 86400
    mag, xyz = quakes["mag"].to_numpy(float), to_xyz(quakes["longitude"], quakes["latitude"])
    drop = np.zeros(len(quakes), bool)
    for i in range(len(quakes)):
        near = np.linalg.norm(xyz - xyz[i], axis=1) <= chord(300 if mag[i] >= 8 else 100)
        drop |= near & (t > t[i]) & (t <= t[i] + days) & (mag < mag[i])
    return quakes[~drop]


def load():
    deaths = pd.read_csv(CACHE / "deaths.csv")
    damage = pd.read_csv(CACHE / "damage_gdp.csv")
    p = pd.read_csv(CACHE / "population.csv")
    g = pd.DataFrame([(r["countryiso3code"], int(r["date"]), r["value"])
                      for r in json.loads((CACHE / "gdp.json").read_text())[1] if r["countryiso3code"]],
                     columns=["code", "year", "gdp"]).pivot(index="code", columns="year", values="gdp").astype(float)
    q = pd.read_csv(CACHE / "quakes.csv")
    q["year"] = q["time"].str[:4].astype(int)
    q = q[q["type"] == "earthquake"]
    features = json.loads((CACHE / "countries.geojson").read_text())["features"]
    return deaths, damage, p, g, q, features


def mean_pop(p: pd.DataFrame, years: range) -> pd.Series:
    d = p[p["code"].notna() & p["year"].isin(years)]
    return d.groupby("code")["population_historical"].mean()


def main(n_points: int = 3_000_000) -> dict:
    deaths, damage, p, gdp, quakes, features = load()
    names = p[p["code"].notna()].groupby("code")["entity"].first()
    out: dict = {}

    def summary(s: pd.Series, top: int = 10) -> dict:
        s = s.dropna().sort_values(ascending=False)
        return {"japan": float(s["JPN"]), "rank": rank_of(s, "JPN"), "n": len(s), "median": float(s.median()),
                "top": [[names.get(c, c), float(v)] for c, v in s.head(top).items()]}

    for label, years in {"all": range(2000, 2025), "no2011": [y for y in range(2000, 2025) if y != 2011]}.items():
        pop = mean_pop(p, range(2000, 2025))
        pop = pop[pop >= MIN_POP]
        t = damage_tables(yearly_matrix(damage, DAMAGE, years), gdp, pop)
        d = yearly_matrix(deaths, DEATHS, years).reindex(pop.index[pop.index.str.len() == 3]).fillna(0.0)
        out[f"loss_{label}"] = {"usd": summary(t["usd"]), "pct_gdp": summary(t["pct"]),
                                "deaths_per_million": summary(d.mean(axis=1) / pop.reindex(d.index) * 1e6)}
        if label == "all":
            temp = yearly_matrix(deaths, "total_dead_extreme_temperature_yearly", years).reindex(d.index).fillna(0.0)
            no_temp = d - temp
            out["deaths_without_temperature"] = {
                "all": summary(no_temp.mean(axis=1) / pop.reindex(d.index) * 1e6),
                "without_own_peak": summary(without_own_peak(no_temp).mean(axis=1) / pop.reindex(d.index) * 1e6)}
            m = yearly_matrix(damage, DAMAGE, years).reindex(t.index)
            out["without_own_peak"] = {
                "pct_gdp_yearly_mean": summary(m.mean(axis=1)), "pct_gdp": summary(without_own_peak(m).mean(axis=1)),
                "deaths_median_year": summary(d.median(axis=1) / pop.reindex(d.index) * 1e6),
                "deaths_per_million": summary(without_own_peak(d).mean(axis=1) / pop.reindex(d.index) * 1e6)}

    conc = {}
    for label, years in {"1980": range(1980, 2025), "2000": range(2000, 2025)}.items():
        c = concentration(yearly_matrix(deaths, DEATHS, years), mean_pop(p, years))
        conc[label] = {k: summary(c[k]) for k in ["top1", "top2", "median_rate", "mean_rate"]}
        conc[label]["peak_year"] = int(c.loc["JPN", "peak_year"])
        if label == "1980":
            c.assign(name=c.index.map(names)).to_csv(HERE / "output" / "concentration.csv")
    out["concentration"] = conc

    pts = land_points(features, n_points)
    pop = mean_pop(p, range(2000, 2025))
    area = pts.groupby("code").size() * EARTH_AREA / n_points
    keep = [c for c in area.index if pop.get(c, 0) >= MIN_POP and area[c] >= 1000]
    sel = pts[pts["code"].isin(keep)].reset_index(drop=True)
    shallow = quakes[quakes["depth"] <= 100]
    variants = {"main": (shallow, 100, 50), "r50": (shallow, 50, 50), "r200": (shallow, 200, 50),
                "all_depth": (quakes, 100, 50), "no2011": (shallow[shallow["year"] != 2011], 100, 49),
                "m7": (shallow[shallow["mag"] >= 7], 100, 50),
                "no_aftershocks": (without_aftershocks(shallow), 100, 50),
                "to1999": (shallow[shallow["year"] <= 1999], 100, 24), "from2000": (shallow[shallow["year"] >= 2000], 100, 26)}
    out["quake_density"] = {}
    for k, (q, r, y) in variants.items():
        s = quake_density(sel, q, r, y)
        out["quake_density"][k] = summary(s)
        if k == "main":
            s.rename("per_year").to_frame().assign(name=s.index.map(names)).to_csv(HERE / "output" / "quake_density.csv")
    small = [c for c in area.index if pop.get(c, 0) >= 1e5 and area[c] >= 1000]
    out["quake_density_pop100k"] = summary(
        quake_density(pts[pts["code"].isin(small)].reset_index(drop=True), shallow, 100, 50), 12)

    jpn = next(f["geometry"] for f in features if f["properties"]["ADM0_A3"] == "JPN")
    near = pd.concat([pts[pts["code"] == "JPN"][["lon", "lat"]], coast_points(jpn)], ignore_index=True)
    cmt = read_gcmt((CACHE / "gcmt.ndk").read_text(errors="ignore"))
    share = {"japan_land_share": float(area["JPN"] / area.drop("ATA").sum())}
    for name, cat, spans in [("usgs", quakes, [(1976, 2025), (2000, 2009), (2011, 2024), (2011, 2020), (2015, 2024)]),
                             ("gcmt", cmt, [(1976, 2020), (2000, 2009)])]:
        for lo, hi in spans:
            s = cat[cat["year"].between(lo, hi)]
            share[f"{name}_{lo}_{hi}"] = {"n": len(s), **{str(km): share_near(near, s, km) for km in (100, 200, 370, 1000)}}
    out["quake_share"] = share
    (HERE / "output").mkdir(exist_ok=True)
    (HERE / "output" / "results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    for k, v in main().items():
        print("\n##", k)
        for kk, vv in v.items():
            print(kk, json.dumps(vv, ensure_ascii=False)[:700])
