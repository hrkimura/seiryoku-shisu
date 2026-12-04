import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import muni_crime as mc  # noqa: E402
import muni_theft as mt  # noqa: E402
from estimate import ols  # noqa: E402


def _w(x0, y0, x1, text):
    return f'<word xMin="{x0}" yMin="{y0}" xMax="{x1}" yMax="{y0 + 7}">{text}</word>'


def _hk_page(name, y_name, years, totals, thefts, y0=100.0, step=9.8):
    """北海道の表の1市町村分。名前の語は真ん中の行より y_name だけ上にずれて置かれる。"""
    ws = []
    for i, (yr, t, th) in enumerate(zip(years, totals, thefts)):
        y = y0 + i * step
        ws.append(_w(93.1, y, 121.2, yr))
        if t is not None:
            ws.append(_w(130.0, y, 149.0, t))
        if th is not None:
            ws.append(_w(285.0, y, 300.0, th))
        ws.append(_w(330.0, y, 349.0, "999"))  # 窃盗の隣の列(知能犯)は読まない
    ws.append(_w(36.5, y0 + 2 * step - y_name, 92.0, name))
    return '<page width="595" height="842">' + "\n".join(ws) + "</page>"


YEARS = ["平成28年", "平成29年", "平成30年", "令和元年", "令和２年"]


def test_hk_rows_columns_and_offset_name():
    html = "<doc>" + _hk_page("札幌市", 1.4, YEARS, ["1,000", "900", "800", "700", None],
                              ["600", None, "500", "4,321", None]) + "</doc>"
    r = mt.hk_rows(html)
    assert [x[1] for x in r] == [2016, 2017, 2018, 2019, 2020]
    assert [x[0] for x in r] == [None, None, "札幌市", None, None]
    assert r[3][2:] == (700, 4321)
    assert r[1][3] is None and r[4][2] is None


def test_hk_rows_tolerance_does_not_reach_next_row():
    html = "<doc>" + _hk_page("札幌市", mt.HK_ROW_TOL + 0.5, YEARS, ["1"] * 5, ["1"] * 5) + "</doc>"
    assert all(x[0] is None for x in mt.hk_rows(html))
    html = "<doc>" + _hk_page("札幌市", mt.HK_ROW_TOL - 0.5, YEARS, ["1"] * 5, ["1"] * 5) + "</doc>"
    assert mt.hk_rows(html)[2][0] == "札幌市"


def test_hokkaido_theft_blocks_and_blank_zero():
    rows = [(None, 2016, 10, 5), (None, 2017, 10, None), ("札幌市", 2018, 10, 4), (None, 2019, None, None),
            (None, 2020, 3, 2),
            (None, 2016, 1, 1), (None, 2017, 1, 1), ("名前のない町", 2018, 1, 1), (None, 2019, 1, 1), (None, 2020, 1, 1)]
    out = mt.hokkaido_theft(rows)
    assert out[2017]["01100"] == 0  # 総数があって窃盗が空欄 → 0件
    assert "01100" not in out.get(2019, {})  # 行全体が空欄(0件の年)は読まない
    assert out[2016]["01100"] == 5 and out[2020]["01100"] == 2
    assert sum(len(v) for v in out.values()) == 4


def test_tokyo_types_sums():
    cols = ["市区町丁", "総合計", "侵入窃盗計", "非侵入窃盗計", "非侵入窃盗自動車盗", "非侵入窃盗オートバイ盗",
            "非侵入窃盗自転車盗", "非侵入窃盗万引き"]
    d = pd.DataFrame([["千代田区丸の内１丁目", "9", "9", "9", "9", "9", "9", "9"],
                      ["千代田区計", "100", "10", "70", "1", "2", "30", "20"],
                      ["八王子市計", "50", "5", "30", "0", "0", "10", "15"]], columns=cols)
    t = mt.tokyo_types(d).set_index("code")
    assert list(t.index) == ["13101", "13201"]
    assert t.loc["13101"].to_dict() == {"theft": 80, "侵入盗": 10, "乗り物盗": 33, "万引き": 20, "その他の非侵入盗": 17}
    assert t.loc["13201", "その他の非侵入盗"] == 5


def test_kanagawa_types_reads_after_header_and_dashes():
    nums = "100  10  1  1  1  1  1  5  30  2  3  25  60  4  5  20  -  -  1  30"
    text = "\n".join(["  横 浜 市   999  1  2", "    窃盗犯 手口別 市区町村別 認知件数", f"  横 浜 市   {nums}",
                      f"    鶴 見 区   {nums.replace('100', '7', 1)}", "  清 川 村   1  2  3",
                      f"  清 川 村   {nums.replace('100', '9', 1)}"])
    k = mt.kanagawa_types(text).set_index("code")
    assert list(k.index) == ["14100", "14402"]
    assert k.loc["14100"].to_dict() == {"theft": 100, "侵入盗": 10, "乗り物盗": 30, "万引き": 20, "その他の非侵入盗": 40}
    assert k.loc["14402", "theft"] == 9


def test_main_fit_matches_direct_ols():
    rng = np.random.default_rng(1)
    n = 120
    m = pd.DataFrame({"code": [f"{i:05d}" for i in range(n)], "pref": rng.integers(1, 4, n), "dfs": rng.uniform(0, 2, n),
                      "lr0": rng.normal(size=n), "lpop0": rng.normal(10, 1, n), "fs0": rng.uniform(0, 4, n)})
    m["dlr"] = 0.1 * m["dfs"] + rng.normal(0, 0.05, n)
    r = mt.main_fit(m)
    want = ols(m.assign(unit=m["code"]), "dlr", "dfs", ["lr0", "lpop0", "fs0"], fe=["pref"], cluster="unit")
    assert (r["係数"], r["下"], r["上"], r["n"]) == pytest.approx((want.coef, *want.ci, n), abs=1e-12)


@pytest.mark.skipif(not (mc.RAW / "01_r03-r07.pdf").exists(), reason="生データなし")
def test_real_tables_match_published_totals():
    c = mt.collect()
    hk = c[(c["pref"] == 1)]
    # 北海道の表の「市」13,660 +「町村」1,295(令和7年の窃盗犯の認知件数)
    assert hk[hk["year"] == 2025]["theft"].sum() == 13660 + 1295
    assert hk.set_index(["year", "code"]).loc[(2019, "01100"), "theft"] == 7273
    kn = c[(c["pref"] == 14) & (c["year"] == 2019)]
    assert kn["theft"].sum() == 30381 - 21  # 表の総数から「発生地不明等」を除いた値
    assert kn["万引き"].sum() == 4320 and kn["侵入盗"].sum() == 3415
    tk = c[c["pref"] == 13]
    assert (tk[mt.TYPES[1:]].sum(axis=1) == tk["theft"]).all()


def test_hk_rows_word_order_and_split_name():
    page = _hk_page("音威子府村", 1.0, YEARS, ["1,234"] * 5, ["5"] * 5)
    words = page.split("\n")
    head, body = words[0].split(">", 1)
    ws = [body] + words[1:-1] + [words[-1].replace("</page>", "")]
    ws = ws[::-1]  # 語の並びが上下逆でも行は上から返す
    ws.append(_w(20.0, 100 + 2 * 9.8 - 1.0, 35.0, "中川郡"))
    html = "<doc>" + head + ">" + "\n".join(ws) + "</page></doc>"
    r = mt.hk_rows(html)
    assert [x[1] for x in r] == [2016, 2017, 2018, 2019, 2020]
    assert r[2][0] == "中川郡音威子府村" and r[2][2] == 1234


def test_hokkaido_theft_skips_bad_blocks_and_continues():
    good = [(None, 2016, 1, 1), (None, 2017, 1, 1), ("札幌市", 2018, 1, 1), (None, 2019, 1, 1), (None, 2020, 1, 1)]
    bad_years = [(None, 2016, 1, 1), (None, 2016, 1, 1), ("函館市", 2018, 1, 1), (None, 2019, 1, 1), (None, 2020, 1, 1)]
    two_names = [(None, 2016, 1, 1), ("小樽市", 2017, 1, 1), ("旭川市", 2018, 1, 1), (None, 2019, 1, 1), (None, 2020, 1, 1)]
    out = mt.hokkaido_theft(bad_years + two_names + good)
    assert set(out[2016]) == {"01100"}
    tail = [(None, 2016, 1, 1), (None, 2017, 1, 1), ("札幌市", 2018, 1, 1), (None, 2019, 1, 1)]
    assert mt.hokkaido_theft(tail) == {}  # 名前の行の後ろに2行ない
    six = good + [(None, 2021, 7, 7)]
    assert mt.hokkaido_theft(six)[2016] == {"01100": 1} and 2021 not in mt.hokkaido_theft(six)


def test_tokyo_types_commas_blanks_and_duplicates():
    cols = ["市区町丁", "総合計", "侵入窃盗計", "非侵入窃盗計", "非侵入窃盗自動車盗", "非侵入窃盗オートバイ盗",
            "非侵入窃盗自転車盗", "非侵入窃盗万引き"]
    d = pd.DataFrame([["島しょ計", "9", "9", "9", "9", "9", "9", "9"],
                      ["千代田区計", "1,500", "1,000", "2,000", "", "", "10", "5"],
                      ["千代田区計", "1", "1", "1", "1", "1", "1", "1"]], columns=cols)
    t = mt.tokyo_types(d)
    assert len(t) == 1
    assert t.iloc[0].to_dict() == {"code": "13101", "theft": 3000, "侵入盗": 1000, "乗り物盗": 10, "万引き": 5,
                                   "その他の非侵入盗": 1985}


def test_kanagawa_types_commas_dash_and_rows_after_bad_line():
    nums = "1,200  10  1  1  1  1  1  5  30  2  3  25  60  4  5  -  1  1  1  30"
    text = "\n".join([f"  清 川 村   {nums}", "    窃盗犯 手口別 市区町村別 認知件数", "  市区町村", "  不 明 な 行   1  2",
                      "  ほげ村   " + nums, f"  鶴 見 区   {nums.replace('1,200', '9', 1)}", f"  横 浜 市   {nums}"])
    k = mt.kanagawa_types(text).set_index("code")
    assert list(k.index) == ["14100"]  # 見出しの前の清川村は読まない。市の行より前の区の行は、どの市か決まらないので読まない
    assert k.loc["14100"].to_dict() == {"theft": 1200, "侵入盗": 10, "乗り物盗": 30, "万引き": 0, "その他の非侵入盗": 60}
