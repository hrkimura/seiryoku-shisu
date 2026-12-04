import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import covid_shock as cs  # noqa: E402
import industry_shiftshare as iss  # noqa: E402
import muni_foreign as mf  # noqa: E402
import synth  # noqa: E402


# ---- muni_foreign ----
class FakeNames(mf.Names):
    def __init__(self):
        self.code = {(1, "札幌市"): "01100", (1, "札幌市中央区"): "01100", (1, "札幌市北区"): "01100",
                     (1, "函館市"): "01202", (1, "鶴居村"): "01667", (4, "富谷市"): "04216"}


def test_pref_of_and_num():
    assert mf.pref_of("北海道") == 1 and mf.pref_of("東京都") == 13 and mf.pref_of("大阪府") == 27
    assert mf.pref_of("京都府") == 26 and mf.pref_of("神奈川県") == 14
    assert mf.pref_of("札幌市") is None and mf.pref_of(None) is None
    assert mf.num(3) == 3 and mf.num(2.0) == 2 and mf.num("=SUM(A1)") is None and mf.num(True) is None


def test_names_variants():
    n = FakeNames()
    assert n(1, "阿寒郡鶴居村") == "01667"
    assert n(1, "札幌市（総数）") == "01100"
    assert n(1, "札幌市（中央区）") == "01100"
    assert n(4, "黒川郡富谷町") == "04216"      # 名前が変わった町
    assert n(1, "存在しない村") is None


def test_parse_2014_uses_children_not_parent():
    rs = [()] * 4 + [
        ("北海道", "札幌市", None, 99999),      # 式が数値になった年: 区の合計と二重に数えない
        (None, None, "中央区", 10),
        (None, None, "北区", 5),
        (None, "函館市", None, 7),
        (None, "阿寒郡", None, "=SUM()"),
        (None, None, "鶴居村", 3),
    ]
    assert mf.parse_2014(rs, FakeNames()) == {"01100": 15, "01202": 7, "01667": 3}


def test_parse_2014_city_without_children_at_end():
    rs = [()] * 4 + [("北海道", "函館市", None, 7)]
    assert mf.parse_2014(rs, FakeNames()) == {"01202": 7}


def test_parse_2019_skips_pref_and_wards():
    rs = [(None, "北海道", "北海道", 100), (None, "札幌市", "札幌市", 15), (None, None, "中央区", 10),
          (None, "函館市", "函館市", 7), (None, "総数", None, 999)]
    assert mf.parse_2019(rs, FakeNames()) == {"01100": 15, "01202": 7}


def test_parse_2020_long():
    rs = [("2020", "総数", "総数", "総数", 999), ("2020", "北海道", "総数", "総数", 100),
          ("2020", "北海道", "札幌市（総数）", "総数", 15), ("2020", "北海道", "札幌市（中央区）", "総数", 10),
          ("2020", "北海道", "阿寒郡鶴居村", "総数", 3), ("2020", "北海道", "阿寒郡鶴居村", "留学", 1)]
    assert mf.parse_2020(rs, FakeNames()) == {"01100": 15, "01667": 3}


def test_parse_coded_wards_to_city():
    rs = [("01000", "北海道", 100), ("01100", "札幌市", 15), ("01101", "札幌市中央区", 10), ("01102", "札幌市北区", 5),
          ("27128", "大阪市中央区", 4), ("13100", "特別区部", 50), ("13101", "千代田区", 2), ("01202", "函館市", 7),
          (None, "総数", 999), ("01203", "小樽市", "-")]
    assert mf.parse_coded(rs, 0, 2) == {"01100": 15, "27100": 4, "13101": 2, "01202": 7}


def test_is_ward():
    assert mf.is_ward("01101") and mf.is_ward("27128")
    assert not mf.is_ward("01100") and not mf.is_ward("13101") and not mf.is_ward("01202")


# ---- covid_shock ----
def _panel():
    rows = []
    for p in (1, 2, 3):
        for y in (2014, 2015, 2019, 2021, 2025):
            rows.append({"pref": p, "year": y, "pop": 1000 * p, "fshare": p + y / 1000,
                         **{f"y_{k}": p * 0.1 + (y - 2014) * 0.01 * p for k in cs.OUTCOMES}})
    return pd.DataFrame(rows)


def test_long_diff():
    d = cs.long_diff(_panel(), 2019, 2021).set_index("pref")
    assert d.loc[2, "d_fshare"] == pytest.approx(0.002)
    assert d.loc[3, "d_y_theft"] == pytest.approx(0.06)
    assert d.loc[3, "start_y_theft"] == pytest.approx(0.3 + 0.15)


def test_build_exposure_and_density():
    fr = cs.build(_panel(), pd.Series({1: 10, 2: 10, 3: 30}), pd.Series({1: 10.0, 2: 20.0, 3: 30.0}))
    d = fr["停止 2019→2021"].set_index("pref")
    assert d.loc[3, "E"] == pytest.approx(100 * 30 / 3000)
    assert d.loc[2, "log_density"] == pytest.approx(np.log(2000 / 20))
    assert set(fr) == set(cs.PERIODS) | {"事前 2014→2019"}


def test_exposure_counts_reads_statuses(tmp_path):
    head = [None, "総数", "留学", "技能実習１号イ", "技能実習\n２号ロ", "家族滞在"]
    body = [[None] * 6] * 3 + [head, ["総数", 0, 0, 0, 0, 0]] + [[f"p{i}", 9, i, 1, 2, 5] for i in range(1, 48)]
    body += [["注", 0, 1000, 1000, 1000, 0]]
    pd.DataFrame(body).to_excel(tmp_path / "s.xlsx", header=False, index=False)
    e = cs.exposure_counts(tmp_path / "s.xlsx")
    assert e[1] == 1 + 1 + 2 and e[47] == 47 + 3 and len(e) == 47 and e.name == "exposed"


# ---- industry_shiftshare ----
TABLE = """［参考-６］外国人労働者数（産業別）
                      令和元年 対前年増減率        令和２年 対前年増減率
 外国人労働者総数            1,000    10.0%   1,100    10.0%
 建設業                   100    25.0%     110    10.0%
 製造業                   200    -20.0%     220    10.0%
 情報通信業                 100    0.0%     110    10.0%
 卸売業、小売業              100    0.0%     110    10.0%
 宿泊業、飲食サービス業          100    0.0%     110    10.0%
 教育、学習支援業              100    0.0%     110    10.0%
 医療、福祉                 100    0.0%     110    10.0%
 サービス業（他に分類されないもの）    100    0.0%     110    10.0%
 その他                  100    0.0%     110    10.0%
注1：各年10月末現在。
"""


def test_parse_reference_table_and_backcast():
    d = iss.parse_reference_table(TABLE)
    assert set(d["year"]) == {2019, 2020}
    assert d[(d.year == 2020) & (d.sector == "製造業")]["workers"].item() == 220
    assert d[(d.year == 2019) & (d.sector == "製造業")]["growth"].item() == pytest.approx(-0.2)
    w = iss.national_workers([TABLE])
    assert w.loc[2018, "建設業"] == pytest.approx(100 / 1.25)
    assert w.loc[2018, "製造業"] == pytest.approx(200 / 0.8)
    assert list(w.index) == [2018, 2019, 2020]


def test_year_era():
    assert iss._year("令和元年") == 2019 and iss._year("平成28年") == 2016 and iss._year("令和７年".replace("７", "7")) == 2025


def test_instrument_allocates_national_counts():
    shares = pd.DataFrame({"A": [30.0, 10.0], "B": [0.0, 20.0]}, index=pd.Index([1, 2], name="pref"))
    workers = pd.DataFrame({"A": [40.0], "B": [10.0]}, index=[2020])
    z = iss.instrument(shares, workers, pd.Series({1: 100.0, 2: 200.0})).set_index("pref")
    assert z.loc[1, "A"] == pytest.approx(30 / 40 * 40 / 100 * 100)
    assert z.loc[2, "Z"] == pytest.approx((10 / 40 * 40 + 20 / 20 * 10) / 200 * 100)
    assert (z["year"] == 2020).all()


def test_rotemberg_weights_sum_to_one_and_recover_iv():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(1, 21):
        for y in range(2015, 2021):
            a, b = rng.normal(), rng.normal()
            x = a + b + rng.normal() * 0.1
            rows.append({"pref": p, "year": y, "A": a, "B": b, "fshare": x, "y": 2 * x + rng.normal() * 0.1})
    t = pd.DataFrame(rows)
    r = iss.rotemberg(t, "y", ["A", "B"], [])
    assert r["alpha"].sum() == pytest.approx(1.0) and list(r["sector"]) == ["A", "B"]
    assert (r["alpha"] * r["beta"]).sum() == pytest.approx(2.0, abs=0.1)


# ---- synth ----
def test_far_out():
    assert synth.far_out(pd.Series([0, 1, 2, 3, 4])) == pytest.approx(3 + 3 * 2)


def test_jumps_and_treated():
    foreign = pd.DataFrame({"code": ["a"] * 3 + ["b"] * 3 + ["c"] * 3 + ["d"] * 3 + ["e"] * 3,
                            "year": [1, 2, 3] * 5,
                            "foreign": [10, 10, 60, 10, 11, 12, 10, 11, 11, 10, 10, 11, 10, 12, 12]})
    pop = pd.Series({k: 1000 for k in "abcde"})
    j = synth.jumps(foreign, pop)
    assert j[(j.code == "a") & (j.year == 3)]["dshare"].item() == pytest.approx(5.0)
    tr = synth.treated(j)
    assert list(tr["code"]) == ["a"] and tr["t0"].item() == 3 and tr["cut"].item() == synth.far_out(j["dshare"])
    flat = pd.DataFrame({"code": list("abcde"), "year": 1, "dshare": [0.0] * 5})
    assert synth.treated(flat).empty           # 境ちょうど(0)は超えたとみなさない


def test_simplex_weights_recover_mixture():
    x0 = np.array([[0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0], [5.0, 5.0, 5.0, 5.0]])
    x1 = 0.25 * x0[0] + 0.75 * x0[1]
    w = synth.simplex_weights(x0, x1)
    assert w.sum() == pytest.approx(1.0) and (w >= -1e-9).all()
    assert w == pytest.approx([0.25, 0.75, 0.0], abs=1e-3)


def test_synth_one_effect():
    years = [1, 2, 3, 4, 5]
    y = pd.DataFrame([[1, 2, 3, 4, 5], [1, 2, 3, 4, 5], [5, 4, 3, 2, 1]], index=["u", "d1", "d2"], columns=years, dtype=float)
    y.loc["u", [4, 5]] += 0.5
    r = synth.synth_one(y, "u", ["d1", "d2"], 4)
    assert r["effect"] == pytest.approx(0.5, abs=1e-3)
    assert r["n_pre"] == 3 and r["n_post"] == 2 and r["rmspe_pre"] < 1e-3
    y.loc["u", [1]] += 0.3                      # 候補が1つなら重みは1で、ずれは u − d1 そのもの
    r = synth.synth_one(y, "u", ["d1"], 4)
    assert r["rmspe_pre"] == pytest.approx(np.sqrt(0.09 / 3))
    assert r["ratio"] == pytest.approx(0.5 / np.sqrt(0.09 / 3))


def test_summarize_ratio():
    out = pd.DataFrame({"effect": [0.1, 0.3], "dshare_post": [1.0, 3.0], "p": [0.05, 0.5]})
    s = synth.summarize(out)
    assert s["per_pt"] == pytest.approx(0.1) and s["n"] == 2 and s["share_p_below_0.1"] == 0.5


# ---- daynight ----
def test_daynight_extract(tmp_path):
    import openpyxl
    import daynight
    wb = openpyxl.Workbook()
    ws = wb.active
    for _ in range(10):
        ws.append([None])
    def row(area, sex, age, night, day, ratio):
        r = ["a", "13_東京都", area, sex, age, night] + [0] * 11 + [day] + [0] * 6 + [ratio]
        ws.append(r)
    row("13000_東京都", "0_総数", "00_総数", 100, 116, 116.0)
    row("13000_東京都", "1_男", "00_総数", 50, 60, 120.0)
    row("13000_東京都", "0_総数", "01_15歳未満", 10, 10, 100.0)
    row("07546_双葉町", "0_総数", "00_総数", "-", 997, "-")
    wb.save(tmp_path / "d.xlsx")
    d = daynight.extract(tmp_path / "d.xlsx")
    assert list(d["code"]) == ["13000", "07546"]
    assert d.loc[0, "ratio"] == 116.0 and d.loc[0, "day"] == 116 and d.loc[0, "name"] == "東京都"
    assert np.isnan(d.loc[1, "night"]) and np.isnan(d.loc[1, "ratio"])


def test_residualize_removes_fixed_effects():
    t = pd.DataFrame({"pref": [1, 1, 2, 2], "year": [1, 2, 1, 2], "v": [1.0, 3.0, 10.0, 14.0]})
    r = iss.residualize(t, ["v"], [])
    assert r["v"].to_numpy() == pytest.approx([0.5, -0.5, -0.5, 0.5])


# ---- police_check / crime の検挙件数 ----
def test_pref_code_variants():
    import police_check as pc
    assert pc.pref_code("北海道") == 1 and pc.pref_code("東京都") == 13 and pc.pref_code("大 阪 府") == 27
    assert pc.pref_code("神奈川県") == 14 and pc.pref_code("合計") is None and pc.pref_code(None) is None


def test_police_staff_finds_column(tmp_path):
    import openpyxl
    import police_check as pc
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append([None, "（単位：人）"])
    ws.append(["部門", "一 般 行 政", "教  育", "警  察", "消  防"])
    for i, p in enumerate(pc.crime.PREFS, start=1):
        ws.append([p + ("" if p == "北海道" else "県"), 1, 2, 100 + i, 0])
    ws.append(["合計", 0, 0, 99999, 0])
    wb.save(tmp_path / "t.xlsx")
    s = pc.police_staff(tmp_path / "t.xlsx")
    assert len(s) == 47 and s[1] == 101 and s[47] == 147 and s.name == "police"


def test_police_staff_rejects_missing_prefs(tmp_path):
    import openpyxl
    import police_check as pc
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["部門", "警察"])
    ws.append(["北海道", 5])
    wb.save(tmp_path / "t.xlsx")
    with pytest.raises(ValueError):
        pc.police_staff(tmp_path / "t.xlsx")


def test_initial_x_year():
    import police_check as pc
    d = pd.DataFrame({"pref": [1, 1, 2, 2], "year": [2014, 2015, 2014, 2015], "v": [3.0, 9.0, 5.0, 9.0]})
    cols = pc.initial_x_year(d, "v")
    assert cols == ["c0_v_2015"]
    assert list(d["c0_v_2015"]) == [0.0, 3.0, 0.0, 5.0]


def test_csv_cleared_columns():
    import crime
    rows = ["第３表,,,刑法犯総数", ",,認知件数,認知件数,認知件数,認知件数,検挙件数,検挙件数"]
    for lab in crime.ROWS:
        rows.append(f"{lab},計,10,20,0,0,3,4")
    text = "\n".join(rows)
    rec = crime._blocks_from_csv_text(text)[0]
    clr = crime._blocks_from_csv_text(text, "cleared")[0]
    assert rec[0] == (10, 20) and clr[0] == (3, 4) and len(clr) == len(crime.ROWS)


def test_pdf_cleared_tokens():
    import crime
    line = "北 海 道        28,160    32,013    -3,853    -12.0     12,216    13,033    -817       -6.3"
    text = "第３表  刑法犯総数 都道府県別 認知・検挙件数\n" + "\n".join([line] * len(crime.ROWS))
    assert crime._blocks_from_pdf_text(text)[0][0] == (28160, 32013)
    assert crime._blocks_from_pdf_text(text, "cleared")[0][0] == (12216, 13033)


def test_parse_passes_field_through():
    import crime
    vals = {lab: 0 for lab in crime.ROWS}
    for p in crime.PREFS:
        vals[p] = 1
    for lab, members in crime.REGIONS.items():
        vals[lab] = len(members)
    vals["北海道"] = vals["札幌"] = 1
    vals["総数"] = 47
    csv_rows = ["第３表,,,刑法犯総数"]
    for lab in crime.ROWS:
        v = vals[lab]
        csv_rows.append(f"{lab},計,{v},{v},0,0,{2 * v},{2 * v}")
    text = "\n".join(csv_rows + ["第４表,,,窃盗犯総数"] + csv_rows[1:])
    rec = crime.parse(text, 2021, "csv")
    clr = crime.parse(text, 2021, "csv", "cleared")
    assert (rec["n"] == 1).all() and (clr["n"] == 2).all()
    pdf_lines = [f"{lab}    {vals[lab]}  {vals[lab]}  0  0.0  {2 * vals[lab]}  {2 * vals[lab]}  0  0.0" for lab in crime.ROWS]
    pdf = "\n".join(["第３表 刑法犯総数 都道府県別"] + pdf_lines + ["第４表 窃盗犯総数 都道府県別"] + pdf_lines)
    assert (crime.parse(pdf, 2017, "pdf", "cleared")["n"] == 2).all()
    assert (crime.parse(pdf, 2017, "pdf")["n"] == 1).all()


def test_add_cleared_logs():
    import police_check as pc
    d = pd.DataFrame({"pop": [1e5], "c_total": [10.0], "c_theft": [4.0], "y_total": [np.log(40.0)], "y_theft": [np.log(8.0)]})
    out = pc.add_cleared_logs(d)
    assert out["y_cl_theft"].item() == pytest.approx(np.log(4.0))
    assert out["y_lrate_theft"].item() == pytest.approx(np.log(0.5))
    assert out["y_lrate_total"].item() == pytest.approx(np.log(0.25))
    assert "y_cl_total" not in d


# ---- neighbor ----
def test_cross_km_known_distance():
    import neighbor as nb
    d = nb.cross_km(np.array([139.0]), np.array([35.0]), np.array([139.0, 140.0]), np.array([35.0, 35.0]))
    assert d.shape == (1, 2) and d[0, 0] == pytest.approx(0.0)
    assert d[0, 1] == pytest.approx(91.1, abs=0.5)          # 北緯35度で経度1度 ≒ 91km


def test_neighbor_vars_excludes_self_and_far():
    import neighbor as nb
    units = pd.DataFrame({"code": ["a", "b", "c"], "pop0": [100.0, 200.0, 300.0], "pop1": [100.0, 200.0, 300.0],
                          "for0": [1.0, 2.0, 30.0], "for1": [5.0, 6.0, 60.0], "pred_dfor": [1.0, 4.0, 9.0]})
    dist = np.array([[0.0, 3.0, 50.0]])
    out = nb.neighbor_vars(pd.Series(["a"]), units, dist, 10.0)
    assert out["nb_n"].item() == 1                          # 自分(a)と遠い c は入らない
    assert out["nb_fs0"].item() == pytest.approx(1.0)       # b: 2/200
    assert out["nb_dfs"].item() == pytest.approx(2.0)       # b: 6/200 − 2/200
    assert out["nb_pred"].item() == pytest.approx(2.0)      # b: 4/200
    none = nb.neighbor_vars(pd.Series(["a"]), units, np.array([[0.0, 30.0, 50.0]]), 10.0)
    assert none["nb_n"].item() == 0 and np.isnan(none["nb_dfs"].item())
    edge = nb.neighbor_vars(pd.Series(["a"]), units, np.array([[0.0, 10.0, 50.0]]), 10.0)
    assert edge["nb_n"].item() == 1                         # ちょうど半径の町は入る


def test_cross_km_latitude_and_rows():
    import neighbor as nb
    d = nb.cross_km(np.array([139.0, 139.0]), np.array([35.0, 36.0]), np.array([139.0]), np.array([35.0]))
    assert d[1, 0] == pytest.approx(111.2, abs=0.3)         # 緯度1度 ≒ 111km
    units = pd.DataFrame({"code": ["a", "b"], "pop0": [100.0, 100.0], "pop1": [100.0, 100.0],
                          "for0": [1.0, 1.0], "for1": [1.0, 1.0], "pred_dfor": [0.0, 0.0]})
    out = nb.neighbor_vars(pd.Series(["a", "x"]), units, np.array([[0.0, 1.0], [1.0, 1.0]]), 5.0)
    assert list(out["nb_n"]) == [1, 2]


# ---- sanseito_crime ----
def test_pref_votes_aggregates():
    import sanseito_crime as sc
    u = pd.DataFrame({"pref": [1, 1], "votes22": [1.0, 3.0], "valid22": [100.0, 100.0], "votes25": [10.0, 10.0],
                      "valid25": [100.0, 100.0], "for22": [1.0, 1.0], "pop22": [100.0, 300.0], "for25": [2.0, 6.0],
                      "pop25": [100.0, 300.0], "elderly": [10.0, 30.0]})
    d = sc.pref_votes(u).set_index("pref")
    assert d.loc[1, "share22"] == pytest.approx(2.0) and d.loc[1, "d_share"] == pytest.approx(8.0)
    assert d.loc[1, "d_fshare"] == pytest.approx(100 * (8 / 400 - 2 / 400))
    assert d.loc[1, "elderly"] == pytest.approx(25.0)


def test_pref_crime_rates():
    import sanseito_crime as sc
    panel = pd.DataFrame([{"pref": p, "year": y, "pop": 1e5, "y_total": 5 + 0.1 * (y - 2021)}
                          for p in (1, 2) for y in range(2021, 2025)])
    arrests = pd.DataFrame([{"pref": p, "year": y, "fpersons": p * (y - 2020)} for p in (1, 2) for y in range(2021, 2025)])
    d = sc.pref_crime(panel, arrests).set_index("pref")
    assert d.loc[1, "farrest"] == pytest.approx(3.0) and d.loc[2, "farrest"] == pytest.approx(6.0)
    assert d.loc[1, "d_farrest"] == pytest.approx(3.0)
    assert d.loc[1, "d_crime"] == pytest.approx(0.3)


def test_city_units_merges_wards():
    import sanseito_crime as sc
    u = pd.DataFrame({"codes": ["27128", "27102+27103", "08201+08202"], "votes22": [1.0, 1.0, 5.0],
                      "valid22": [10.0, 10.0, 50.0], "votes25": [2.0, 2.0, 10.0], "valid25": [10.0, 10.0, 50.0],
                      "pop22": [100.0, 300.0, 50.0], "for22": [1.0, 3.0, 0.0], "pop25": [100.0, 300.0, 50.0],
                      "for25": [2.0, 6.0, 0.0], "elderly": [10.0, 30.0, 40.0], "manuf": [1.0, 1.0, 7.0],
                      "secondary": [0.0] * 3, "unemp": [0.0] * 3, "log_density": [2.0, 2.0, 3.0]})
    d = sc.city_units(u).set_index("code")
    assert set(d.index) == {"27100", "08201"}
    assert d.loc["08201", "manuf"] == 7.0 and d.loc["08201", "log_density"] == 3.0
    assert d.loc["27100", "votes22"] == 2.0 and d.loc["27100", "elderly"] == pytest.approx(25.0)
    assert d.loc["27100", "d_share"] == pytest.approx(10.0) and d.loc["27100", "d_fshare"] == pytest.approx(1.0)


# ---- chian_figs ----
def test_recorded_and_series(tmp_path):
    import openpyxl
    import chian_figs as cf
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append([None, "年次", "年次", "認知件数", "認知件数"])
    ws.append([None, "（和暦）", "（西暦）", "刑法犯", "窃盗"])
    ws.append([None, "平成14年", "2002年", 2853739, 2377488])
    ws.append([None, "令和6年", "2024年", 737679, 501507])
    ws.append([None, "注", "注記", None, None])
    ws.append([None, None, None, None, None])
    wb.save(tmp_path / "h.xlsx")
    d = cf.recorded(tmp_path / "h.xlsx")
    assert list(d["year"]) == [2002, 2024] and d.loc[0, "total"] == 2853739 and d.loc[1, "theft"] == 501507
    old = cf.HAKUSYO
    cf.HAKUSYO = tmp_path / "h.xlsx"
    try:
        s = cf.series({2024: (1, 1), 2025: (774142, 513931)})
    finally:
        cf.HAKUSYO = old
    assert list(s["year"]) == [2002, 2024, 2025]
    assert s.set_index("year").loc[2024, "total"] == 737679       # 白書にある年は白書の値を使う
    assert s.set_index("year").loc[2025, "theft"] == 513931
    assert s.set_index("year").loc[2025, "total"] == 774142
    assert list(s.columns) == ["year", "total", "theft"]


# ---- utas_crime ----
def test_individuals_codes_and_standardizes():
    import utas_crime as uc
    df = pd.DataFrame({"sanseito": [1, 0, 0], "Q36_6": [5, 3, 99], "Q35_9": [1, 4, 99], "age_g": [1, 2, 3],
                       "male": [1, 0, 1], "Prefecture": [1, 2, 2]})
    pref = pd.DataFrame({"pref": [1, 2], "d_crime": [0.0, 2.0], "farrest": [1.0, 3.0]})
    d = uc.individuals(df, pref)
    assert list(d["threat"].iloc[:2]) == [1.0, 0.0] and np.isnan(d["threat"].iloc[2])
    assert list(d["security"].iloc[:2]) == [1.0, 0.0] and np.isnan(d["security"].iloc[2])
    assert d["d_crime"].iloc[0] == pytest.approx(-1 / np.sqrt(2)) and d["d_crime"].iloc[1] == pytest.approx(1 / np.sqrt(2))
    assert d["pref"].tolist() == [1, 2, 2]
    assert {"sanseito", "age_g", "male"} <= set(d.columns) and d["sanseito"].tolist() == [1, 0, 0]


def test_logit_recovers_direction():
    import utas_crime as uc
    rng = np.random.default_rng(1)
    n = 2000
    x = rng.normal(size=n)
    d = pd.DataFrame({"x": x, "age_g": rng.integers(1, 4, n), "male": rng.integers(0, 2, n),
                      "pref": rng.integers(1, 30, n)})
    d["y"] = (rng.random(n) < 1 / (1 + np.exp(-(-1 + np.log(3) * x)))).astype(float)
    d["other"] = np.where(np.arange(n) < 10, np.nan, 1.0)      # 使わない列の欠損で行を落とさない
    r = uc.logit(d, "y", "x")
    assert r["or"] == pytest.approx(3.0, rel=0.25) and r["lo"] < r["or"] < r["hi"]
    assert r["n"] == n and r["mean_y"] == pytest.approx(d["y"].mean())
    assert r["y"] == "y" and r["x"] == "x" and 0 <= r["p"] < 0.001
    import statsmodels.formula.api as smf
    ref = smf.logit("y ~ x + C(age_g) + male", data=d).fit(disp=0, cov_type="cluster", cov_kwds={"groups": d["pref"]})
    b, se = ref.params["x"], ref.bse["x"]
    assert r["lo"] == pytest.approx(np.exp(b - 1.96 * se)) and r["hi"] == pytest.approx(np.exp(b + 1.96 * se))
