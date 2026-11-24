import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crime  # noqa: E402
import crime_analysis as ca  # noqa: E402
import panel  # noqa: E402
from estimate import ols, tsls  # noqa: E402


def _vals(seed=0):
    rng = np.random.default_rng(seed)
    v = {p: int(rng.integers(100, 1000)) for p in crime.PREFS}
    areas = [int(rng.integers(10, 100)) for _ in range(4)]
    areas.append(v["北海道"] - sum(areas))
    v.update(dict(zip(crime._HOKKAIDO_AREAS, areas)))
    for r, m in crime.REGIONS.items():
        v[r] = sum(v[x] for x in m)
    v["総数"] = sum(v[p] for p in crime.PREFS)
    return v


def test_check_rows_accepts_consistent():
    crime.check_rows(_vals())


@pytest.mark.parametrize("key", ["札幌", "青森", "沖縄", "東京"])
def test_check_rows_rejects_broken(key):
    v = _vals()
    v[key] += 1
    with pytest.raises(ValueError):
        crime.check_rows(v)


def _csv_text(year):
    cur, prev = _vals(1), _vals(2)
    lines = []
    for title, (a, b) in (("第３表,刑法犯", (cur, prev)), ("第４表,窃盗犯", (_vals(5), _vals(6)))):
        lines.append(title)
        lines.append(",都道府県,当年,前年,増減")
        lines.append(",,,")
        for lab in crime.ROWS:
            second = "" if lab == "東京" else "x"
            lines.append(f"{lab},{second},{a[lab]} ,{b[lab]} ,0")
    return "\n".join(lines), cur, prev


def test_parse_csv_reads_both_years():
    text, cur, prev = _csv_text(2024)
    d = crime.parse(text, 2024, "csv")
    tot = d[(d.kind == "total") & (d.year == 2024)].set_index("pref")["n"]
    assert tot[crime.PREF_CODE["東京"]] == cur["東京"]
    assert tot[crime.PREF_CODE["東京"]] == cur["東京"]
    old = d[(d.kind == "theft") & (d.year == 2023)].set_index("pref")["n"]
    assert old[crime.PREF_CODE["沖縄"]] == _vals(6)["沖縄"]
    assert len(d) == 47 * 4


def _pdf_text():
    cur, prev = _vals(3), _vals(4)
    out = ["第３表 刑法犯総数 都道府県別 ……… １１", "第３表 刑法犯総数 都道府県別 認知"]
    for lab in crime.ROWS:
        out.append(f"{lab}      {cur[lab]:,}   {prev[lab]:,}   -1   -0.1   5   6")
    out.append("第４表 窃盗犯総数 都道府県別 認知")
    th = _vals(7)
    for lab in crime.ROWS:
        out.append(f"{lab}      {th[lab]:,}   {prev[lab]:,}   -1   -0.1   5   6")
    return "\n".join(out), cur, th


def test_parse_pdf_skips_toc_and_reads_rows():
    text, cur, th = _pdf_text()
    d = crime.parse(text, 2016, "pdf")
    got = d[(d.kind == "total") & (d.year == 2016)].set_index("pref")["n"]
    assert got[crime.PREF_CODE["大阪"]] == cur["大阪"]
    got = d[(d.kind == "theft") & (d.year == 2016)].set_index("pref")["n"]
    assert got[crime.PREF_CODE["大阪"]] == th["大阪"]
    assert len(d) == 47 * 4


def test_parse_rejects_short_table():
    text, _, _ = _csv_text(2024)
    with pytest.raises(ValueError):
        crime.parse("\n".join(text.splitlines()[:30]), 2024, "csv")


@pytest.mark.parametrize("raw,code", [("京　　都", 26), ("北海道", 1), ("東京都", 13), ("13：東京都", 13),
                                      ("鹿 児 島", 46), ("未定・不詳", None), ("総数", None)])
def test_pref_code(raw, code):
    assert panel.pref_code(raw) == code


@pytest.mark.parametrize("raw,g", [("韓国・朝鮮", "韓国・朝鮮"), ("01_012：（朝鮮）", "韓国・朝鮮"),
                                   ("02アジア　　11中国", "中国"), ("01_037：ベトナム", "ベトナム"),
                                   ("05_187：ブラジル", "ブラジル"),
                                   ("01_011：韓国", "韓国・朝鮮"), ("02アジア　　23韓国", "韓国・朝鮮"), ("01_007：インド", None), ("総数", None)])
def test_group_of(raw, g):
    assert panel._group_of(raw) == g


def test_shift_share_leave_one_out():
    rows = []
    for y, (a1, a2, b1, b2) in {2012: (10, 0, 30, 0), 2013: (20, 0, 90, 0)}.items():
        rows.append({"pref": 1, "year": y, **{g: 0.0 for g in panel.ALL}, "中国": a1})
        rows.append({"pref": 2, "year": y, **{g: 0.0 for g in panel.ALL}, "中国": b1})
    f = pd.DataFrame(rows)
    f["total"] = f[panel.ALL].sum(axis=1)
    ss = ca.shift_share(f).set_index(["pref", "year"])["pred"]
    # 県1の予測は県2の伸び(3倍)で、県2の予測は県1の伸び(2倍)で膨らむ
    assert ss[(1, 2013)] == pytest.approx(30)
    assert ss[(2, 2013)] == pytest.approx(60)
    assert ss[(1, 2012)] == pytest.approx(10)


def _sim(n_pref=40, n_year=8, beta=0.5, seed=0):
    rng = np.random.default_rng(seed)
    p = np.repeat(np.arange(n_pref), n_year)
    t = np.tile(np.arange(n_year), n_pref)
    a = rng.normal(size=n_pref)[p]
    g = rng.normal(size=n_year)[t]
    z = rng.normal(size=len(p))
    u = rng.normal(size=len(p))
    d = z + u + a
    y = beta * d + a + g + 2 * u + 0.1 * rng.normal(size=len(p))
    return pd.DataFrame({"pref": p, "year": t, "d": d, "z": z, "y": y, "w": rng.uniform(1, 3, len(p))})


def test_tsls_recovers_beta_under_endogeneity():
    s = _sim()
    iv = tsls(s, "y", "d", "z")
    ls = ols(s, "y", "d")
    assert abs(iv.coef - 0.5) < 3 * iv.se
    assert ls.coef > 0.5 + 0.5  # 最小二乗は内生性で上に偏る
    assert iv.first_stage_f > 50
    assert iv.n == len(s)


def test_ols_exact_and_weights():
    s = _sim()
    s["y2"] = 2.0 * s["d"] + s["pref"] * 0.3 + s["year"] * 0.1
    for w in (None, "w"):
        f = ols(s, "y2", "d", weight=w)
        assert f.coef == pytest.approx(2.0)
        assert f.se < 1e-6


def test_cluster_se_reasonable():
    s = _sim(seed=5)
    fits = [tsls(_sim(seed=k), "y", "d", "z").coef for k in range(30)]
    se = tsls(s, "y", "d", "z").se
    assert 0.5 < se / np.std(fits) < 2.0


def test_fit_ci():
    f = ols(_sim(), "y", "d")
    assert f.ci[0] == pytest.approx(f.coef - 1.96 * f.se)
    assert f.ci[1] == pytest.approx(f.coef + 1.96 * f.se)


def test_weighted_ols_matches_numpy_and_cluster_se_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    s = _sim(seed=2)
    x = np.column_stack([s["d"], np.ones(len(s)), pd.get_dummies(s["pref"], drop_first=True, dtype=float),
                         pd.get_dummies(s["year"], drop_first=True, dtype=float)])
    for w in (None, "w"):
        ww = np.ones(len(s)) if w is None else s["w"].to_numpy()
        r = sm.WLS(s["y"].to_numpy(), x, weights=ww).fit(cov_type="cluster", cov_kwds={"groups": s["pref"].to_numpy()})
        f = ols(s, "y", "d", weight=w)
        assert f.coef == pytest.approx(r.params[0], rel=1e-8)
        assert f.se == pytest.approx(r.bse[0], rel=1e-6)
        assert f.n == len(s)


def test_weighted_tsls_differs_from_unweighted_and_matches_manual():
    s = _sim(seed=3)
    s["w"] = np.where(s["pref"] < 20, 1.0, 5.0)
    s["y"] = s["y"] + 2.0 * s["d"] * (s["pref"] >= 20)
    a, b = tsls(s, "y", "d", "z"), tsls(s, "y", "d", "z", weight="w")
    assert abs(a.coef - b.coef) > 0.3
    sq = np.sqrt(s["w"].to_numpy())
    xc = np.column_stack([np.ones(len(s)), pd.get_dummies(s["pref"], drop_first=True, dtype=float),
                          pd.get_dummies(s["year"], drop_first=True, dtype=float)])
    Z = np.column_stack([s["z"], xc]) * sq[:, None]
    X = np.column_stack([s["d"], xc]) * sq[:, None]
    Y = s["y"].to_numpy() * sq
    P = Z @ np.linalg.pinv(Z.T @ Z) @ Z.T
    beta = np.linalg.pinv(X.T @ P @ X) @ (X.T @ P @ Y)
    assert b.coef == pytest.approx(beta[0], rel=1e-6)


def test_first_stage_f_is_squared_t():
    s = _sim(seed=4)
    fs = ols(s, "d", "z")
    assert tsls(s, "y", "d", "z").first_stage_f == pytest.approx((fs.coef / fs.se) ** 2)


def test_missing_in_unused_column_keeps_rows():
    s = _sim()
    s["other"] = np.nan
    s.loc[0, "y"] = np.nan
    assert ols(s, "y", "d").n == len(s) - 1
    assert tsls(s, "y", "d", "z").n == len(s) - 1
