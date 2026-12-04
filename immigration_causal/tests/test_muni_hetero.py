import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import muni_hetero as mh  # noqa: E402
from estimate import ols  # noqa: E402


def test_muni_features_parses_codes_and_shares():
    ssdse = pd.DataFrame({"SSDSE-A-2026": ["R01100", "R13101", "R131010", "X"], "B1103": [100, 10, 1, 1],
                          "C2208": [1000, 200, 1, 1], "C220837": [100, 20, 0, 0], "C220841": [300, 50, 0, 0]})
    dn = pd.DataFrame({"code": ["13101", "99999"], "ratio": [1500.0, 1.0]})
    base = pd.DataFrame({"ベトナム": [3.0, 1.0], "総数": [10.0, 4.0]}, index=["01100", "13101"])
    f = mh.muni_features(ssdse, dn, base).set_index("code")
    assert list(f.index) == ["01100", "13101"]  # 「R+5桁」以外の行は使わない
    assert f.loc["01100", "manu"] == pytest.approx(0.1)
    assert f.loc["13101", "retail"] == pytest.approx(0.25)
    assert f.loc["13101", "habitable"] == 10
    assert f.loc["13101", "daynight"] == 1500 and np.isnan(f.loc["01100", "daynight"])
    assert f.loc["01100", "viet"] == pytest.approx(0.3) and f.loc["13101", "viet"] == pytest.approx(0.25)


def test_add_features_density():
    m = pd.DataFrame({"code": ["01100", "13101"], "pop0": [1000.0, 50.0]})
    f = pd.DataFrame({"code": ["13101", "01100"], "habitable": [5.0, 10.0]})
    out = mh.add_features(m, f).set_index("code")
    assert out.loc["01100", "dens"] == pytest.approx(np.log(100))
    assert out.loc["13101", "dens"] == pytest.approx(np.log(10))


def _muni(n=400, seed=0, g=0.03):
    rng = np.random.default_rng(seed)
    m = pd.DataFrame({"code": [f"{i:05d}" for i in range(n)], "pref": rng.integers(1, 6, n),
                      "dfs": rng.uniform(0, 3, n), "lr0": rng.normal(size=n), "lpop0": rng.normal(10, 1, n),
                      "fs0": rng.uniform(0, 5, n), "dens": rng.normal(5, 1, n), "daynight": rng.normal(100, 10, n)})
    z = (m["dens"] - m["dens"].mean()) / m["dens"].std()
    m["dlr"] = 0.05 * m["dfs"] + g * m["dfs"] * z + 0.2 * z + 0.1 * m["lr0"] + rng.normal(0, 0.03, n)
    return m


def test_interaction_recovers_and_controls_moderator():
    m = _muni()
    r = mh.interaction(m, "dens")
    assert r["交差項"] == pytest.approx(0.03, abs=0.01)
    assert r["平均での効果"] == pytest.approx(0.05, abs=0.01)
    assert r["下"] < r["交差項"] < r["上"] and r["n"] == 400
    assert r["調整変数"] == "人口密度(log)"
    t = m.assign(unit=m["code"], z=(m["dens"] - m["dens"].mean()) / m["dens"].std())
    t["inter"] = t["dfs"] * t["z"]
    want = ols(t, "dlr", "inter", ["dfs", "lr0", "lpop0", "fs0", "z"], fe=["pref"], cluster="unit")
    assert r["交差項"] == pytest.approx(want.coef, abs=1e-12)
    assert [r["下"], r["上"]] == pytest.approx(list(want.ci), abs=1e-12)
    main = ols(t, "dlr", "dfs", ["inter", "lr0", "lpop0", "fs0", "z"], fe=["pref"], cluster="unit")
    assert r["平均での効果"] == pytest.approx(main.coef, abs=1e-12)


def test_interaction_drops_missing_and_does_not_double_control():
    m = _muni()
    m.loc[:9, "daynight"] = np.nan
    assert mh.interaction(m, "daynight")["n"] == 390
    r = mh.interaction(m, "lpop0")  # 統制にある変数は z を重ねて足さない(同じ列が2本になる)
    t = m.assign(unit=m["code"], z=(m["lpop0"] - m["lpop0"].mean()) / m["lpop0"].std())
    t["inter"] = t["dfs"] * t["z"]
    want = ols(t, "dlr", "inter", ["dfs", "lr0", "lpop0", "fs0"], fe=["pref"], cluster="unit")
    assert r["交差項"] == pytest.approx(want.coef, abs=1e-12)


def test_by_pref_separate_regressions():
    m = _muni()
    p = mh.by_pref(m).set_index("県")
    assert sorted(p.index) == [1, 2, 3, 4, 5]
    t = m[m["pref"] == 3].assign(unit=lambda x: x["code"]).reset_index(drop=True)
    want = ols(t, "dlr", "dfs", ["lr0", "lpop0", "fs0"], fe=[], cluster="unit")
    assert p.loc[3, "係数"] == pytest.approx(want.coef, abs=1e-12)
    assert [p.loc[3, "下"], p.loc[3, "上"]] == pytest.approx(list(want.ci), abs=1e-12)
    assert p.loc[3, "n"] == len(t)
    assert p.loc[3, "外国人の割合の変化の平均"] == pytest.approx(t["dfs"].mean())
    assert p.loc[3, "2020年の外国人の割合の平均"] == pytest.approx(t["fs0"].mean())
