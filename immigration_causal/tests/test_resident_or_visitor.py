import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resident_or_visitor as rv  # noqa: E402
from estimate import tsls  # noqa: E402
from heterogeneity import base_controls  # noqa: E402
from lag_check import iv_multi  # noqa: E402

N = np.nan
YEARS = ["H28", "H29", "H30", "R元", "R2", "R3", "R4", "R5", "R6", "R7"]


def _raw():
    """犯罪情勢 図表3-3-3 と同じ並び(列1=区分、列2=国籍、列3=うち来日、列4〜13=年)。"""
    def row(c1, c2, c3, vals):
        return [N, c1, c2, c3] + list(vals)
    rows = [row("図表：３－３－３（国籍等別刑法犯検挙状況）", N, N, [N] * 10),
            row(N, N, "年次", YEARS),
            row("区分", N, N, [N] * 10),
            row("外国人検挙件数(件)", N, N, range(100, 110)),
            row(N, N, "うち来日", range(50, 60)),
            row(N, "中国", N, range(30, 40)),
            row(N, N, "うち来日", range(20, 30)),
            row(N, "タイ", N, range(10, 20)),
            row(N, N, "うち来日", range(1, 11)),
            row("外国人検挙人員(人)", N, N, range(80, 90)),
            row(N, N, "うち来日", range(40, 50)),
            row(N, "中国", N, range(15, 25)),
            row(N, N, "うち来日", range(5, 15)),
            row("※　検挙件数は、…", N, N, [N] * 10)]
    return pd.DataFrame(rows)


def test_parse_nationality_reads_visitor_rows_by_block():
    p = rv.parse_nationality(_raw()).set_index(["国籍", "year"])
    assert set(p.index.get_level_values(0)) == {"中国", "タイ"}
    assert p.loc[("中国", 2016), "cases"] == 20 and p.loc[("中国", 2025), "cases"] == 29
    assert p.loc[("中国", 2019), "persons"] == 8
    assert p.loc[("タイ", 2025), "cases"] == 10
    assert np.isnan(p.loc[("タイ", 2025), "persons"])
    assert len(p) == 20


def test_national_residents_groups_china_with_taiwan(monkeypatch):
    f = pd.DataFrame({"pref": [1, 2, 1], "year": [2025, 2025, 2024], "total": 0})
    for g in rv.panel.ALL:
        f[g] = 0.0
    f["中国"], f["台湾"], f["米国"] = [10.0, 5.0, 1.0], [2.0, 3.0, 0.0], [7.0, 0.0, 0.0]
    monkeypatch.setattr(rv.panel, "foreign_panel", lambda: f)
    r = rv.national_residents().set_index(["国籍", "year"])["residents"]
    assert r[("中国", 2025)] == 20 and r[("中国", 2024)] == 1
    assert r[("アメリカ", 2025)] == 7
    assert set(r.index.get_level_values(0)) == set(rv.RESIDENT_GROUPS)


def test_nationality_table_rates():
    res = pd.DataFrame({"国籍": ["中国", "タイ"], "year": [2025, 2025], "residents": [2000.0, 500.0]})
    t = rv.nationality_table(_raw(), res).set_index("国籍")
    assert len(t) == 2
    assert t.loc["中国", "件数/千人"] == pytest.approx(1000 * 29 / 2000)
    assert t.loc["中国", "人員/千人"] == pytest.approx(1000 * 14 / 2000)
    assert t.loc["中国", "件数/人員"] == pytest.approx(29 / 14)
    assert t.loc["タイ", "件数/千人"] == pytest.approx(1000 * 10 / 500)


def test_pref_adjacency_uses_distance_threshold():
    # 経度1度≒91km(北緯35度)。県1と県2の役場は約9km、県3は約90km離れている
    u = pd.DataFrame({"code": ["01001", "02001", "02002", "03001", "04001"],
                      "lon": [135.0, 135.1, 135.5, 136.5, N], "lat": [35.0, 35.0, 35.0, 35.0, 35.0]})
    adj = rv.pref_adjacency(u)
    assert adj.values.tolist() == [[1, 2]]
    assert rv.pref_adjacency(u, km=50).values.tolist() == [[1, 2]]  # 県2の2つ目の役場(135.5)と県3は約91km
    assert rv.pref_adjacency(u, km=100).values.tolist() == [[1, 2], [2, 3]]
    assert list(adj.columns) == ["a", "b"]


def test_pref_adjacency_north_south_distance():
    # 緯度0.1度は約11.1km(地球の半径6371km)。経度は同じ
    u = pd.DataFrame({"code": ["05001", "06001"], "lon": [140.0, 140.0], "lat": [39.0, 39.1]})
    assert rv.pref_adjacency(u, km=11.2).values.tolist() == [[5, 6]]
    assert rv.pref_adjacency(u, km=11.1).empty


def test_neighbor_share_weights_by_population():
    d = pd.DataFrame({"pref": [1, 2, 3], "year": 2020, "pop": [100.0, 300.0, 50.0],
                      "fshare": [1.0, 3.0, 9.0], "pred_share": [2.0, 4.0, 6.0]})
    adj = pd.DataFrame({"a": [1, 1], "b": [2, 3]})
    out = rv.neighbor_share(d, adj).set_index("pref")
    assert out.loc[1, "nb_fshare"] == pytest.approx((3 * 300 + 9 * 50) / 350)
    assert out.loc[1, "nb_pred"] == pytest.approx((4 * 300 + 6 * 50) / 350)
    assert out.loc[2, "nb_fshare"] == pytest.approx(1.0)  # 2の隣は1だけ(組は両向きに使う)
    assert out.loc[3, "nb_pred"] == pytest.approx(2.0)


def test_add_outcomes_rates_per_100k():
    d = pd.DataFrame({"pref": [1], "year": [2020], "pop": [2e5], "theft": [300.0]})
    a = pd.DataFrame({"pref": [1], "year": [2020], "fcases": [10], "fpersons": [4]})
    o = rv.add_outcomes(d, a).iloc[0]
    assert (o["y_fc"], o["y_fp"], o["y_lv"]) == pytest.approx((5.0, 2.0, 150.0))


def _panel(n=47, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(1, n + 1):
        z0, s = rng.uniform(1, 3), rng.uniform(0.05, 0.3)
        w0, v = rng.uniform(1, 3), rng.uniform(0.05, 0.3)  # 隣の県の予想される割合は自分の県と独立に動く
        for t in range(2014, 2026):
            z, w = z0 + s * (t - 2014) + rng.normal(0, 0.05), w0 + v * (t - 2014) + rng.normal(0, 0.05)
            rows.append({"pref": p, "year": t, "fshare": z + rng.normal(0, 0.05), "pred_share": z, "pop": 1e6,
                         "nb_fshare": w + rng.normal(0, 0.05), "nb_pred": w, "log_fguest": rng.normal()})
    d = pd.DataFrame(rows)
    for k in ("fc", "fp", "lv", "theft"):
        d[f"y_{k}"] = 2.0 * d["fshare"] - 1.0 * d["nb_fshare"] + d["pref"] * 0.1 + rng.normal(0, 0.1, len(d))
    return d


def test_tourism_check_years_and_control():
    d = _panel()
    tour = d[["pref", "year", "log_fguest"]]
    r = rv.tourism_check(d.drop(columns="log_fguest"), tour)
    assert len(r) == 8 and (r["n"] == 47 * 5).all()
    assert list(dict.fromkeys(r["確認"])) == ["1. 観光 2019〜2023 宿泊者数なし", "1. 観光 2019〜2023 +外国人延べ宿泊者数(log)"]
    t = d[d["year"].between(2019, 2023)].reset_index(drop=True)
    tt, c = base_controls(t, "fc", 2019)
    want = tsls(tt, "y_fc", "fshare", "pred_share", c + ["log_fguest"])
    got = r[(r["結果"] == "fc") & r["確認"].str.contains("宿泊者数\\(log\\)")].iloc[0]
    assert got["係数"] == pytest.approx(want.coef, abs=1e-10)
    assert got["下"] == pytest.approx(want.coef - 1.96 * want.se, abs=1e-10)
    assert got["上"] == pytest.approx(want.coef + 1.96 * want.se, abs=1e-10)
    no = r[(r["結果"] == "fc") & r["確認"].str.contains("宿泊者数なし")].iloc[0]
    assert no["係数"] == pytest.approx(tsls(tt, "y_fc", "fshare", "pred_share", c).coef, abs=1e-10)


def test_neighbor_check_periods_and_values():
    d = _panel()
    r = rv.neighbor_check(d)
    assert len(r) == 8
    assert (r[r["結果"].isin(["theft", "lv"])]["n"] == 47 * 12).all()
    assert (r[r["結果"].isin(["fc", "fp"])]["n"] == 47 * 7).all()
    t = d[d["year"].between(2019, 2025)].reset_index(drop=True)
    tt, c = base_controls(t, "fp", 2019)
    fit = iv_multi(tt, "y_fp", ["fshare", "nb_fshare"], ["pred_share", "nb_pred"], c)
    se = np.sqrt(np.diag(fit["v"]))
    own = r[(r["結果"] == "fp") & r["確認"].str.endswith("自分の県")].iloc[0]
    nb = r[(r["結果"] == "fp") & r["確認"].str.endswith("隣の県")].iloc[0]
    assert own["係数"] == pytest.approx(fit["b"][0], abs=1e-10)
    assert nb["係数"] == pytest.approx(fit["b"][1], abs=1e-10)
    assert nb["上"] == pytest.approx(fit["b"][1] + 1.96 * se[1], abs=1e-10)
    assert own["下"] == pytest.approx(fit["b"][0] - 1.96 * se[0], abs=1e-10)
    assert own["係数"] == pytest.approx(2.0, abs=0.3)
    assert nb["係数"] == pytest.approx(-1.0, abs=0.3)


@pytest.mark.skipif(not rv.SEIANKI.exists(), reason="生データなし")
def test_real_table_matches_published_values():
    p = rv.parse_nationality(pd.read_excel(rv.SEIANKI, sheet_name="3-3-3", header=None)).set_index(["国籍", "year"])
    # 犯罪情勢(令和7年)図表3-3-3 の値
    assert p.loc[("ベトナム", 2025), "cases"] == 7293 and p.loc[("ベトナム", 2025), "persons"] == 1913
    assert p.loc[("タイ", 2022), "cases"] == 67
    assert p.groupby("国籍").size().eq(10).all()
