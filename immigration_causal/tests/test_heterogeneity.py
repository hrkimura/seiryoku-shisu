import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import heterogeneity as h  # noqa: E402
from estimate import ols  # noqa: E402
from lag_check import iv_multi  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _panel(seed=0, n_pref=200, years=range(2014, 2026), b=0.3, g=-0.1, endog=True):
    """効果が b + g×(標準化した始めの年の外国人の割合) の人工パネル。外国人の割合は誤差と相関する。"""
    rng = np.random.default_rng(seed)
    pops = np.exp(rng.normal(14, 0.8, n_pref))
    rows = []
    for p in range(n_pref):
        a, z0, slope = rng.normal(), rng.uniform(0.5, 3), rng.uniform(0.05, 0.3)
        for t in years:
            z = z0 + slope * (t - 2014) + rng.normal(0, 0.05)
            e = rng.normal(0, 0.05)
            x = z + rng.normal(0, 0.05) + (1.5 * e if endog else 0)
            rows.append({"pref": p + 1, "year": t, "fshare": x, "pred_share": z, "pop": pops[p], "e": e, "a": a})
    d = pd.DataFrame(rows)
    f0 = d[d["year"] == 2014].set_index("pref")["fshare"]
    m = d["pref"].map((f0 - f0.mean()) / f0.std())
    y = d["a"] + 0.02 * (d["year"] - 2014) + (b + g * m) * d["fshare"] + d["e"]
    for k in h.KINDS:
        d[f"y_{k}"] = y
    return d


def test_std():
    s = h.std(pd.Series([1.0, 2.0, 3.0]))
    assert s.tolist() == pytest.approx([-1, 0, 1])


def test_base_controls_uses_base_year_level():
    d = pd.DataFrame({"pref": [1, 1, 2, 2], "year": [2019, 2020] * 2, "y_theft": [5.0, 9.0, 7.0, 1.0]})
    out, cols = h.base_controls(d, "theft", 2019)
    assert cols == ["b_theft_2020"]
    assert out["b_theft_2020"].tolist() == [0, 5.0, 0, 7.0]


def test_add_moderators_standardizes_at_base_year():
    d = pd.DataFrame({"pref": [1, 1, 2, 2], "year": [2014, 2015] * 2, "fshare": [1.0, 3.0, 2.0, 4.0],
                      "pred_share": [1.0, 1.0, 1.0, 2.0], "pop": [100.0, 999.0, 10000.0, 1.0]})
    fixed = pd.DataFrame({"pref": [2, 1], "habitable": [1000.0, 1.0], "daynight": [90.0, 110.0]})
    out = h.add_moderators(d, 2014, fixed).set_index(["pref", "year"])
    s = 1 / np.sqrt(2)  # 2つの値を標準化すると ±1/√2
    assert out.loc[(1, 2015), "fx_pop"] == pytest.approx(3.0 * -s)  # 2014年の人口で決まる(2015年の999は使わない)
    assert out.loc[(2, 2015), "zx_fs0"] == pytest.approx(2.0 * s)
    assert out.loc[(1, 2014), "fx_dens"] == pytest.approx(1.0 * s)  # 100/1 > 10000/1000
    assert out.loc[(1, 2015), "fx_daynight"] == pytest.approx(3.0 * s)
    assert "fx_dens" not in h.add_moderators(d, 2014).columns


def test_pref_row_recovers_interaction_under_endogeneity():
    t = h.add_moderators(_panel(), 2014)
    r = h.pref_row(t, "theft", ["fs0"], 2014)
    assert r["主効果"] == pytest.approx(0.3, abs=0.03)
    assert r["×fs0"] == pytest.approx(-0.1, abs=0.03)
    assert r["×fs0_下"] < r["×fs0"] < r["×fs0_上"]
    assert r["主効果_下"] < r["主効果"] < r["主効果_上"]
    assert r["n"] == 200 * 12
    assert r["結果"] == "theft"
    tt, c = h.base_controls(t, "theft", 2014)
    fit = iv_multi(tt, "y_theft", ["fshare", "fx_fs0"], ["pred_share", "zx_fs0"], c)
    se = np.sqrt(np.diag(fit["v"]))
    assert [r["主効果_下"], r["主効果_上"]] == pytest.approx([fit["b"][0] - 1.96 * se[0], fit["b"][0] + 1.96 * se[0]], abs=1e-12)
    assert [r["×fs0_下"], r["×fs0_上"]] == pytest.approx([fit["b"][1] - 1.96 * se[1], fit["b"][1] + 1.96 * se[1]], abs=1e-12)


def test_run_pref_labels_and_periods():
    d = _panel(n_pref=60)
    fixed = pd.DataFrame({"pref": range(1, 61), "habitable": np.linspace(1, 5, 60), "daynight": np.linspace(90, 110, 60)})
    r = h.run_pref(d, fixed)
    want = {"A: 2014〜2025、×人口": (12, ["pop"]), "A2: 2014〜2025、×人口と×外国人の割合": (12, ["pop", "fs0"]),
            "B: 2014〜2019、×人口": (6, ["pop"]), "B: 2019〜2025、×人口": (7, ["pop"]),
            "A3: 2014〜2025、×密度": (12, ["dens"]), "A4: 2014〜2025、×密度と×外国人の割合": (12, ["dens", "fs0"]),
            "A5: 2014〜2025、×昼夜間人口比率": (12, ["daynight"]),
            "B': 2014〜2019、×外国人の割合": (6, ["fs0"]), "B': 2019〜2025、×外国人の割合": (7, ["fs0"])}
    assert list(dict.fromkeys(r["式"])) == list(want)
    for label, (ny, mods) in want.items():
        g = r[r["式"] == label]
        assert list(g["結果"]) == list(h.KINDS)
        assert (g["n"] == 60 * ny).all()
        assert g[[f"×{m}" for m in mods]].notna().all().all()
    a = want_start = 2019
    t = h.add_moderators(d[d["year"].between(a, 2025)].reset_index(drop=True), a, fixed)
    got = r[(r["式"] == "B: 2019〜2025、×人口") & (r["結果"] == "theft")].iloc[0]
    assert got["×pop"] == pytest.approx(h.pref_row(t, "theft", ["pop"], want_start)["×pop"], abs=1e-12)
    assert len(h.run_pref(d)) == 4 * 3


def test_run_muni_matches_direct_regression():
    rng = np.random.default_rng(3)
    n = 300
    m = pd.DataFrame({"code": [f"{i:05d}" for i in range(n)], "pref": rng.integers(1, 6, n),
                      "dfs": rng.uniform(0, 2, n), "lr0": rng.normal(size=n), "lpop0": rng.normal(10, 1, n),
                      "fs0": rng.uniform(0, 5, n)})
    zf = (m["fs0"] - m["fs0"].mean()) / m["fs0"].std()
    m["dlr"] = 0.05 * m["dfs"] - 0.04 * m["dfs"] * zf + 0.1 * m["lr0"] + rng.normal(0, 0.05, n)
    r = h.run_muni(m).set_index("式")
    c2 = r.loc["C': 市区町村 2019→2025、×外国人の割合(最小二乗)"]
    assert c2["×fs0"] == pytest.approx(-0.04, abs=0.01)
    assert c2["主効果"] == pytest.approx(0.05, abs=0.01)
    t = m.assign(unit=m["code"], inter=m["dfs"] * ((m["lpop0"] - m["lpop0"].mean()) / m["lpop0"].std()))
    want = ols(t, "dlr", "inter", ["dfs", "lr0", "lpop0", "fs0"], fe=["pref"], cluster="unit")
    c1 = r.loc["C: 市区町村 2019→2025、×人口(最小二乗)"]
    assert c1["×pop"] == pytest.approx(want.coef, abs=1e-12)
    assert [c1["×pop_下"], c1["×pop_上"]] == pytest.approx(list(want.ci), abs=1e-12)
    main = ols(t, "dlr", "dfs", ["inter", "lr0", "lpop0", "fs0"], fe=["pref"], cluster="unit")
    assert c1["主効果"] == pytest.approx(main.coef, abs=1e-12)
    assert [c1["主効果_下"], c1["主効果_上"]] == pytest.approx(list(main.ci), abs=1e-12)
    assert (r["結果"] == "total").all()
    assert (r["n"] == n).all()


def test_pref_fixed_parses_ssdse_and_daynight(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    out = tmp_path / "output"
    out.mkdir()
    lines = ["SSDSE-E-2026,Prefecture,B1101,B1103", "年度,,2024,2024", "地域コード,都道府県,総面積,可住地面積",
             "R00000,全国,999,888", "R01000,北海道,100,55", "R13000,東京都,20,14", "R13101,千代田区,1,1"]
    (raw / "SSDSE-E-2026.csv").write_bytes("\n".join(lines).encode("cp932"))
    pd.DataFrame({"code": ["00000", "01000", "13000", "13101"], "name": ["全国", "北海道", "東京都", "千代田区"],
                  "night": [1, 1, 1, 1], "day": [1, 1, 1, 1], "ratio": [100.0, 99.9, 117.8, 900.0]}).to_csv(out / "daynight_2020.csv", index=False)
    monkeypatch.setattr(h.ca, "ROOT", tmp_path)
    monkeypatch.setattr(h.ca, "OUT", out)
    f = h.pref_fixed()
    assert f["pref"].tolist() == [1, 13]
    assert f["habitable"].tolist() == [55.0, 14.0]
    assert f["daynight"].tolist() == [99.9, 117.8]
    assert f["pref"].dtype.kind == "i" and f["habitable"].dtype.kind == "f"


@pytest.mark.skipif(not (ROOT / "data" / "raw" / "SSDSE-E-2026.csv").exists(), reason="生データなし")
def test_pref_fixed_reads_47_prefectures():
    f = h.pref_fixed().set_index("pref")
    assert len(f) == 47
    assert f.loc[13, "daynight"] > 110 > f.loc[11, "daynight"]  # 東京は昼に人が集まり、埼玉は出ていく
    assert f["habitable"].idxmax() == 1  # 可住地面積は北海道が最大
