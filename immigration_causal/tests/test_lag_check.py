import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lag_check as lc  # noqa: E402
from estimate import ols, tsls  # noqa: E402


def _panel(seed=0, n_pref=30, n_year=12, b=(0.3, -0.2, 0.1), endog=True):
    """県・年の効果、分布ラグの真の係数 b、内生性(誤差と外国人の割合の相関)を持つ人工パネル。"""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_pref):
        a = rng.normal()
        z = np.cumsum(rng.normal(0.2, 0.3, n_year))
        e = rng.normal(0, 0.1, n_year)
        x = z + rng.normal(0, 0.1, n_year) + (2.0 * e if endog else 0)
        for t in range(n_year):
            rows.append({"pref": p, "year": 2012 + t, "fshare": x[t], "pred_share": z[t], "e": e[t], "a": a})
    d = pd.DataFrame(rows).sort_values(["pref", "year"])
    for j in (1, 2):
        d[f"fshare_l{j}"] = d.groupby("pref")["fshare"].shift(j)
        d[f"pred_l{j}"] = d.groupby("pref")["pred_share"].shift(j)
    yr = (d["year"] - 2012) * 0.05
    d["y"] = d["a"] + yr + b[0] * d["fshare"] + b[1] * d["fshare_l1"] + b[2] * d["fshare_l2"] + d["e"]
    d["c1"] = rng.normal(size=len(d))
    return d.dropna().reset_index(drop=True)


def test_single_regressor_matches_existing_estimators():
    d = _panel(1)
    a, b = tsls(d, "y", "fshare", "pred_share", ["c1"]), lc.iv_multi(d, "y", ["fshare"], ["pred_share"], ["c1"])
    assert b["b"][0] == pytest.approx(a.coef, abs=1e-10)
    assert np.sqrt(b["v"][0, 0]) == pytest.approx(a.se, rel=1e-8)
    o, m = ols(d, "y", "fshare", ["c1"]), lc.ols_multi(d, "y", ["fshare"], ["c1"])
    assert m["b"][0] == pytest.approx(o.coef, abs=1e-10)
    assert np.sqrt(m["v"][0, 0]) == pytest.approx(o.se, rel=1e-8)


def test_iv_recovers_lag_coefficients_under_endogeneity():
    d = _panel(2, n_pref=300, b=(0.3, -0.2, 0.1))
    xs, zs = ["fshare", "fshare_l1", "fshare_l2"], ["pred_share", "pred_l1", "pred_l2"]
    iv = lc.iv_multi(d, "y", xs, zs, [])
    assert iv["b"] == pytest.approx([0.3, -0.2, 0.1], abs=0.05)
    ols_b = lc.ols_multi(d, "y", xs, [])["b"]
    assert ols_b[0] > 0.3 + 0.1  # 最小二乗は内生性で上に偏る(操作変数が要る理由の確認)


def test_summarize_sums_lags_with_covariance():
    fit = {"b": np.array([0.2, 0.1]), "v": np.array([[0.04, -0.01], [-0.01, 0.09]]), "n": 5}
    r = lc.summarize(fit, 1)
    se = np.sqrt(0.04 + 0.09 - 0.02)
    assert r["累積"] == pytest.approx(0.3)
    assert r["累積_下"] == pytest.approx(0.3 - 1.96 * se)
    assert r["累積_上"] == pytest.approx(0.3 + 1.96 * se)
    assert (r["ラグ0"], r["ラグ1"], r["n"]) == (0.2, 0.1, 5)


def test_run_uses_same_sample_and_both_specs():
    d = _panel(3, n_pref=20)
    for k in ("total", "theft", "nontheft"):
        d[f"y_{k}"] = d["y"]
    r = lc.run(d.drop(columns=[c for c in d if c.startswith(("fshare_l", "pred_l"))]))
    assert set(r["式"]) == {"事前の式", "2014年の犯罪率×年"}
    assert r["n"].nunique() == 1  # ラグ0と2で標本をそろえている
    assert len(r) == 2 * 3 * 2 * 2
    assert set(r["ラグ数"]) == {0, 2} and set(r["方法"]) == {"最小二乗", "操作変数"}
    assert {"式", "結果", "方法", "ラグ数", "累積", "ラグ0", "ラグ1", "ラグ2"} <= set(r.columns)
    z = r[(r["式"] == "事前の式") & (r["方法"] == "操作変数") & (r["ラグ数"] == 2) & (r["結果"] == "theft")].iloc[0]
    assert z["累積"] == pytest.approx(0.3 - 0.2 + 0.1, abs=0.1)
    t = d.drop(columns=[c for c in d if c.startswith(("fshare_l", "pred_l"))]).sort_values(["pref", "year"])
    for j in (1, 2):
        t[f"fshare_l{j}"] = t.groupby("pref")["fshare"].shift(j)
        t[f"pred_l{j}"] = t.groupby("pref")["pred_share"].shift(j)
    t = t.dropna(subset=["fshare_l2"])
    ref = lc.iv_multi(t, "y", ["fshare", "fshare_l1", "fshare_l2"], ["pred_share", "pred_l1", "pred_l2"], [])
    assert [z["ラグ0"], z["ラグ1"], z["ラグ2"]] == pytest.approx(list(ref["b"]), abs=1e-10)


def test_run_switches_initial_crime_control_by_spec():
    """2014年の値が以後の変化を決める(平均への回帰)データでは、統制の有無で推定が変わる。"""
    d = _panel(4, n_pref=40)
    y14 = d[d["year"] == 2014].set_index("pref")["y"]
    d["y"] = d["y"] - 0.5 * d["pref"].map(y14) * (d["year"] - 2014) * d["fshare"].abs().mean()
    for k in ("total", "theft", "nontheft"):
        d[f"y_{k}"] = d["y"]
    r = lc.run(d.drop(columns=[c for c in d if c.startswith(("fshare_l", "pred_l"))]))
    key = ["結果", "方法", "ラグ数"]
    a = r[r["式"] == "事前の式"].set_index(key)["累積"]
    b = r[r["式"] == "2014年の犯罪率×年"].set_index(key)["累積"]
    assert (a - b).abs().min() > 1e-6
    from crime_robust import add_controls
    dd, ctrl = add_controls(d.drop(columns=[c for c in d if c.startswith(("fshare_l", "pred_l"))]))
    dd = dd.sort_values(["pref", "year"])
    for j in (1, 2):
        dd[f"fshare_l{j}"] = dd.groupby("pref")["fshare"].shift(j)
    t = dd.dropna(subset=["fshare_l2"])
    want = lc.ols_multi(t, "y_theft", ["fshare"], ctrl["theft"])["b"][0]
    got = r[(r["式"] == "2014年の犯罪率×年") & (r["結果"] == "theft") & (r["方法"] == "最小二乗") & (r["ラグ数"] == 0)]
    assert got["累積"].iloc[0] == pytest.approx(want, abs=1e-10)
    want0 = lc.ols_multi(t, "y_theft", ["fshare"], [])["b"][0]
    got0 = r[(r["式"] == "事前の式") & (r["結果"] == "theft") & (r["方法"] == "最小二乗") & (r["ラグ数"] == 0)]
    assert got0["累積"].iloc[0] == pytest.approx(want0, abs=1e-10)
