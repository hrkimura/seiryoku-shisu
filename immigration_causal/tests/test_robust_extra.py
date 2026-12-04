import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import robust_extra as rx  # noqa: E402
from estimate import tsls  # noqa: E402


def _panel(seed=0, n_pref=47, years=range(2014, 2020), b=0.3):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(1, n_pref + 1):
        a, z0 = rng.normal(), rng.uniform(1, 3)
        for t in years:
            z = z0 + 0.2 * (t - 2014) * rng.uniform(0.5, 1.5)
            e = rng.normal(0, 0.05)
            x = z + rng.normal(0, 0.05) + e
            y = a + 0.02 * (t - 2014) + b * x + e
            rows.append({"pref": p, "year": t, "fshare": x, "pred_share": z,
                         "y_total": y, "y_theft": y, "y_nontheft": y, "pop": 1e5 * (1 + p % 7)})
    return pd.DataFrame(rows)


def _shares(n_pref=47, seed=1):
    rng = np.random.default_rng(seed)
    cols = rx.SIX + ["その他"]
    return pd.DataFrame(rng.uniform(1, 10, (n_pref, len(cols))), index=range(1, n_pref + 1), columns=cols)


def test_industry_controls_interacts_share_with_year():
    d = _panel(n_pref=3, years=range(2014, 2017))
    sh = pd.DataFrame({"製造業": [0.1, 0.2, 0.3]}, index=[1, 2, 3])
    out, cols = rx.industry_controls(d, sh, ["製造業"])
    assert cols == ["ind_製造業_2015", "ind_製造業_2016"]
    r = out.set_index(["pref", "year"])
    assert r.loc[(2, 2015), "ind_製造業_2015"] == 0.2
    assert r.loc[(2, 2016), "ind_製造業_2015"] == 0
    assert r.loc[(3, 2016), "ind_製造業_2016"] == 0.3
    assert (r.xs(2014, level="year")[cols] == 0).all().all()


def test_leave_one_out_drops_each_prefecture_once():
    d = _panel(n_pref=12)
    loo = rx.leave_one_out(d, "theft", [])
    assert list(loo["除いた県"]) == list(range(1, 13))
    want = tsls(d[d["pref"] != 5], "y_theft", "fshare", "pred_share", [])
    assert loo.set_index("除いた県").loc[5, "係数"] == pytest.approx(want.coef, abs=1e-12)
    assert (loo["下"] < loo["係数"]).all() and (loo["係数"] < loo["上"]).all()


def test_run_recovers_effect_and_labels():
    r, loo = rx.run(_panel(b=0.3), _shares())
    assert set(r["式"]) == {"基準", "大都市の6都府県を除く", "+製造業×年", "+6業種×年", "2014年の人口で重みづけ"}
    assert len(r) == 15 and len(loo) == 47 * 3
    assert r["係数"].to_numpy() == pytest.approx(0.3, abs=0.05)
    assert set(loo["結果"]) == {"total", "theft", "nontheft"}


def test_run_excludes_big_cities_and_adds_controls():
    d = _panel(b=0.3)
    sh = _shares()
    r, _ = rx.run(d, sh)
    base = r[(r["結果"] == "theft") & (r["式"] == "基準")].iloc[0]
    big = r[(r["結果"] == "theft") & (r["式"] == "大都市の6都府県を除く")].iloc[0]
    from crime_robust import add_controls
    dd, ctrl = add_controls(d)
    want = tsls(dd[~dd["pref"].isin(rx.BIG)], "y_theft", "fshare", "pred_share", ctrl["theft"])
    assert big["係数"] == pytest.approx(want.coef, abs=1e-10)
    assert big["係数"] != pytest.approx(base["係数"], abs=1e-10)
    shn = sh.div(sh.sum(axis=1), axis=0)
    dd2, manu = rx.industry_controls(dd, shn, ["製造業"])
    want_m = tsls(dd2, "y_theft", "fshare", "pred_share", ctrl["theft"] + manu)
    got_m = r[(r["結果"] == "theft") & (r["式"] == "+製造業×年")].iloc[0]
    assert got_m["係数"] == pytest.approx(want_m.coef, abs=1e-10)


def test_leave_one_out_passes_controls():
    from crime_robust import add_controls
    d, ctrl = add_controls(_panel(n_pref=12))
    loo = rx.leave_one_out(d, "theft", ctrl["theft"])
    t = d[d["pref"] != 3]
    want = tsls(t, "y_theft", "fshare", "pred_share", ctrl["theft"])
    assert loo.set_index("除いた県").loc[3, "係数"] == pytest.approx(want.coef, abs=1e-10)
    assert loo.set_index("除いた県").loc[3, "係数"] != pytest.approx(
        tsls(t, "y_theft", "fshare", "pred_share", []).coef, abs=1e-6)


def test_run_six_sectors_and_columns():
    from crime_robust import add_controls
    d, sh = _panel(b=0.3), _shares()
    r, _ = rx.run(d, sh)
    assert list(r.columns) == ["結果", "式", "係数", "下", "上", "F"]
    assert (r["下"] < r["係数"]).all() and (r["係数"] < r["上"]).all() and (r["F"] > 0).all()
    dd, ctrl = add_controls(d)
    shn = sh.div(sh.sum(axis=1), axis=0)
    dd, cols = rx.industry_controls(dd, shn, rx.SIX)
    want = tsls(dd, "y_theft", "fshare", "pred_share", ctrl["theft"] + cols)
    got = r[(r["結果"] == "theft") & (r["式"] == "+6業種×年")].iloc[0]
    assert got["係数"] == pytest.approx(want.coef, abs=1e-8)


def test_run_weights_by_2014_population():
    from crime_robust import add_controls
    d = _panel(b=0.3)
    d.loc[d["year"] == 2015, "pop"] *= 1 + d["pref"] % 5  # 重みは2014年の人口に固定し、各年の人口は使わない
    r, _ = rx.run(d, _shares())
    dd, ctrl = add_controls(d)
    dd["w"] = 1e5 * (1 + dd["pref"] % 7)
    want = tsls(dd, "y_theft", "fshare", "pred_share", ctrl["theft"], weight="w")
    got = r[(r["結果"] == "theft") & (r["式"] == "2014年の人口で重みづけ")].iloc[0]
    assert got["係数"] == pytest.approx(want.coef, abs=1e-10)
    assert got["係数"] != pytest.approx(tsls(dd, "y_theft", "fshare", "pred_share", ctrl["theft"]).coef, abs=1e-8)
