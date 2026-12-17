import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analysis as A  # noqa: E402


def square(lo0, la0, lo1, la1):
    return [[lo0, la0], [lo1, la0], [lo1, la1], [lo0, la1], [lo0, la0]]


def test_rank_ties_share_the_better_rank():
    s = pd.Series({"a": 3.0, "b": 5.0, "c": 3.0, "d": 1.0})
    assert [A.rank_of(s, k) for k in "bacd"] == [1, 2, 2, 4]


def test_top_share():
    assert A.top_share([1, 6, 3], 1) == pytest.approx(0.6)
    assert A.top_share([1, 6, 3], 2) == pytest.approx(0.9)


def test_yearly_matrix_fills_missing_years_and_drops_aggregates():
    df = pd.DataFrame({"code": ["JPN", "JPN", "OWID_WRL", np.nan, "USA"], "year": [2000, 2002, 2000, 2000, 1999],
                       "x": [5.0, 7.0, 99.0, 98.0, 1.0]})
    m = A.yearly_matrix(df, "x", range(2000, 2003))
    assert list(m.index) == ["JPN"] and m.loc["JPN"].tolist() == [5.0, 0.0, 7.0]


def test_concentration_values_and_thresholds():
    m = pd.DataFrame(0.0, index=["AAA", "FEW", "LOW", "TIN", "EDG"], columns=range(20))
    m.loc["AAA", range(11)] = [10.0] * 10 + [100.0]
    m.loc["FEW", range(9)] = 100.0
    m.loc["LOW", range(10)] = 9.9
    m.loc["TIN", range(10)] = 100.0
    m.loc["EDG", range(10)] = 10.0
    pop = pd.Series({"AAA": 2e6, "FEW": 2e6, "LOW": 2e6, "TIN": 0.9e6, "EDG": 1e6})
    c = A.concentration(m, pop)
    assert set(c.index) == {"AAA", "EDG"}
    r = c.loc["AAA"]
    assert r["top1"] == pytest.approx(0.5) and r["top2"] == pytest.approx(0.55)
    assert r["median_rate"] == pytest.approx(5.0) and r["mean_rate"] == pytest.approx(5.0)
    assert r["peak_year"] == 10
    assert c.loc["EDG", "median_rate"] == pytest.approx(5.0) and c.loc["EDG", "mean_rate"] == pytest.approx(5.0)
    assert c.loc["EDG", "top1"] == pytest.approx(0.1)


def test_concentration_rates_are_per_country():
    m = pd.DataFrame([[10.0] * 12, [40.0] * 12], index=["AAA", "BBB"])
    c = A.concentration(m, pd.Series({"AAA": 1e6, "BBB": 2e6}))
    assert c["median_rate"].tolist() == [10.0, 20.0] and c["mean_rate"].tolist() == [10.0, 20.0]


def test_concentration_counts_years_with_a_single_death():
    m = pd.DataFrame([[1.0] * 9 + [200.0]], index=["AAA"])
    assert list(A.concentration(m, pd.Series({"AAA": 1e6})).index) == ["AAA"]


def test_damage_is_computed_per_country():
    share = pd.DataFrame([[1.0, 1.0], [2.0, 4.0]], index=["AAA", "BBB"])
    gdp = pd.DataFrame([[100.0, 100.0], [1000.0, 1000.0]], index=["AAA", "BBB"])
    t = A.damage_tables(share, gdp, pd.Series({"AAA": 1e6, "BBB": 1e6}))
    assert t["usd"].tolist() == pytest.approx([1.0, 30.0]) and t["pct"].tolist() == pytest.approx([1.0, 3.0])


def test_damage_uses_only_years_with_gdp():
    share = pd.DataFrame([[1.0, 2.0, 0.0, 0.0, 4.0], [1.0] * 5, [1.0] * 5], index=["AAA", "GAP", "TIN"], columns=range(5))
    gdp = pd.DataFrame([[100.0, 200.0, 300.0, 400.0, np.nan], [1.0, 1.0, 1.0, np.nan, np.nan], [1.0] * 5],
                       index=["AAA", "GAP", "TIN"], columns=range(5))
    t = A.damage_tables(share, gdp, pd.Series({"AAA": 1e6, "GAP": 2e6, "TIN": 1e5}))
    assert list(t.index) == ["AAA"]
    assert t.loc["AAA", "usd"] == pytest.approx(5 / 4)
    assert t.loc["AAA", "pct"] == pytest.approx(0.5)


def test_without_own_peak_removes_one_year_even_if_tied():
    m = pd.DataFrame([[1.0, 9.0, 2.0], [4.0, 4.0, 1.0], [0.0, 0.0, 0.0], [3.0, 8.0, 1.0]])
    assert A.without_own_peak(m).mean(axis=1).tolist() == [1.5, 2.5, 0.0, 2.0]


def test_chord_matches_great_circle_distance():
    a, b = A.to_xyz([0], [0]), A.to_xyz([1], [0])
    one_degree = np.pi * A.EARTH_KM / 180
    assert np.linalg.norm(a - b) == pytest.approx(A.chord(one_degree))
    assert A.to_xyz([90], [0])[0] == pytest.approx([0, 1, 0], abs=1e-12)
    assert A.to_xyz([0], [90])[0] == pytest.approx([0, 0, 1], abs=1e-12)


def test_sphere_points_are_equal_area():
    lon, lat = A.sphere_points(100_000)
    assert (lat > 30).mean() == pytest.approx(0.25, abs=1e-3)
    assert ((lon > 0) & (lon < 90)).mean() == pytest.approx(0.25, abs=2e-3)
    assert lon.min() >= -180 and lon.max() < 180


def test_inside_handles_holes_and_multipolygons():
    lon, lat = np.array([1.0, 5.0, 9.0, 21.0, 30.0]), np.array([1.0, 5.0, 9.0, 1.0, 1.0])
    poly = [square(0, 0, 10, 10), square(4, 4, 6, 6)]
    assert A.inside({"type": "Polygon", "coordinates": poly}, lon, lat).tolist() == [True, False, True, False, False]
    multi = {"type": "MultiPolygon", "coordinates": [[square(100, 50, 101, 51)], poly, [square(20, 0, 22, 2)]]}
    assert A.inside(multi, lon, lat).tolist() == [True, False, True, True, False]


def test_quake_density_and_share_near():
    pts = pd.DataFrame({"code": ["AAA", "AAA", "BBB"], "lon": [0.0, 10.0, 50.0], "lat": [0.0, 0.0, 0.0]})
    q = pd.DataFrame({"longitude": [0.5, 0.0, 51.0, 120.0], "latitude": [0.0, 0.5, 0.0, 0.0]})
    d = A.quake_density(pts, q, 100, 2)
    assert d["AAA"] == pytest.approx(0.5) and d["BBB"] == 0
    assert A.quake_density(pts, q, 120, 2)["BBB"] == pytest.approx(0.5)
    assert A.share_near(pts[pts["code"] == "AAA"], q, 100) == pytest.approx(0.5)
    assert A.share_near(pts[pts["code"] == "BBB"], q, 120) == pytest.approx(0.25)


def test_land_points_are_labelled():
    f = [{"properties": {"ADM0_A3": "AAA"}, "geometry": {"type": "Polygon", "coordinates": [square(0, 0, 60, 30)]}},
         {"properties": {"ADM0_A3": "BBB"}, "geometry": {"type": "Polygon", "coordinates": [square(60, 0, 120, 30)]}}]
    n = A.land_points(f, 60_000).groupby("code").size()
    assert n["AAA"] / 60_000 == pytest.approx(1 / 24, abs=1e-3) and n["BBB"] / 60_000 == pytest.approx(1 / 24, abs=1e-3)


def ndk(year, lat, lon, exp, moment):
    l1 = f"PDEW {year}/01/01 00:00:00.0 {lat:6.2f} {lon:7.2f}  10.0 5.9 0.0 TEST"
    l5 = "V10" + " " * 46 + f"{moment:7.3f}" + " 1 2 3"
    return [l1, "x", "x", f"{exp:2d}5rest", l5]


def test_read_gcmt():
    text = "\n".join(ndk(2001, 35.5, 140.25, 25, 1.122) + ndk(2002, -10.0, -70.5, 26, 1.0) + ndk(2003, 1.0, 2.0, 25, 1.0))
    g = A.read_gcmt(text)
    assert g["year"].tolist() == [2001, 2002] and g["mag"].tolist() == [6.0, 6.6]
    assert g.loc[0, ["latitude", "longitude"]].tolist() == [35.5, 140.25]
    assert g.loc[1, ["latitude", "longitude"]].tolist() == [-10.0, -70.5]
    assert len(A.read_gcmt(text, 5.0)) == 3


def test_small_islands_count_through_coast_points():
    island = [square(140.0, 27.0, 140.01, 27.01)]
    g = {"type": "MultiPolygon", "coordinates": [[square(0, 0, 10, 10)], island]}
    grid = A.land_points([{"properties": {"ADM0_A3": "AAA"}, "geometry": g}], 10_000)
    q = pd.DataFrame({"longitude": [140.5], "latitude": [27.0]})
    assert A.share_near(grid, q, 100) == 0
    assert A.share_near(A.coast_points(g), q, 100) == 1
    assert len(A.coast_points(g)) == 10 and len(A.coast_points({"type": "Polygon", "coordinates": island})) == 5


def test_without_aftershocks():
    rows = [("2000-01-01", 0.0, 7.0), ("2000-01-02", 0.5, 6.5), ("2000-01-02", 2.0, 6.5), ("2000-12-31", 0.5, 6.1),
            ("2001-01-01", 0.5, 6.1), ("1999-12-31", 0.5, 6.1), ("2000-02-01", 0.5, 7.0),
            ("2010-01-01", 50.0, 8.0), ("2010-01-05", 52.0, 6.1), ("2010-01-05", 53.0, 6.1)]
    q = pd.DataFrame({"time": [r[0] + "T00:00:00.000Z" for r in rows], "longitude": [r[1] for r in rows],
                      "latitude": 0.0, "mag": [r[2] for r in rows]})
    assert A.without_aftershocks(q.iloc[[0, 1, 2, 5]]).index.tolist() == [0, 2, 5]
    assert A.without_aftershocks(q.iloc[[0, 3, 4]]).index.tolist() == [0, 4]
    assert A.without_aftershocks(q.iloc[[0, 6]]).index.tolist() == [0, 6]
    assert A.without_aftershocks(q.iloc[[7, 8, 9]]).index.tolist() == [7, 9]
