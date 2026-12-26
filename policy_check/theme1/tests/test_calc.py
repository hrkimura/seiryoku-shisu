import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import calc


BURDEN = """
  ７    2025   18.2   16.9   10.1    28.3   17.8    46.1   3.0     49.1   477.6    32.9   669.2
昭和45   1970   12.7   12.0   6.1     18.9   5.4     24.3    0.5    24.9   61.0     19.7   75.3
(注)２．令和６年度までは実績、令和７年度は実績見込み、令和８年度は見通しである。
"""


def test_parse_burden_table():
    assert calc.parse_burden_table(BURDEN) == {
        2025: {"rate": 46.1, "ni": 477.6, "gdp": 669.2},
        1970: {"rate": 24.3, "ni": 61.0, "gdp": 75.3},
    }


def _row(label, vals):
    return label + "   " + "  ".join(vals)


def test_parse_row_picks_scenario_and_negative_values():
    first = ["(1.0)"] * 17
    second = ["(▲1.8)", "(▲ 0.2)"] + ["(0.5)"] * 15
    text = "\n".join(["  A   x", _row("PB", first), "  B   x", _row("PB", second)])
    got = calc.parse_row(text, "B", "PB")
    assert list(got) == list(range(2024, 2041))
    assert (got[2024], got[2025], got[2026]) == (-1.8, -0.2, 0.5)
    assert calc.parse_row(text, "A", "PB")[2024] == 1.0


def test_parse_row_rejects_missing_year():
    with pytest.raises(ValueError):
        calc.parse_row("  A   x\n" + _row("PB", ["(1.0)"] * 16), "A", "PB")


def test_take_home():
    h = {"income": 100, "earnings": 80, "deduction": 20, "consumption": 55}
    got = calc.take_home(h, 0.25)
    assert got["narrow"] == pytest.approx(0.8)
    assert got["wide"] == pytest.approx(1 - (20 + 20 + 5) / 120)


def test_years_to():
    assert calc.years_to(121, 100, 0.1) == pytest.approx(2)


def test_party_growth_matches_table_in_proposal():
    assert calc.party_growth(-5, 2, 1) == pytest.approx(2.7, abs=0.05)
    assert calc.party_growth(10, -10, 1) == pytest.approx(-5.7, abs=0.05)
    assert calc.party_growth(-5, 2, 0) == pytest.approx(5.21, abs=0.05)


def test_debt_path():
    got = calc.debt_path(2.0, 0.05, 0.1, {2027: 0.02, 2028: 0.03}, {2027: 0.01, 2028: -0.01}, last=2028)
    y27 = 2.0 * 1.02 / 1.05 - 0.01 + 0.1
    assert got == {2026: 2.0, 2027: pytest.approx(y27), 2028: pytest.approx(y27 * 1.03 / 1.05 + 0.01 + 0.1)}


def test_debt_path_fixed_deficit():
    got = calc.debt_path_fixed_deficit(2.1, 0.05, 0.1, last=2028)
    assert got == {2026: 2.1, 2027: pytest.approx(2.1), 2028: pytest.approx(2.1)}
    assert max(calc.debt_path_fixed_deficit(1, 0.05, 0.1)) == 2040


def test_integration_with_sources():
    r = calc.compute()
    assert r["burden"][2024]["rate"] == 46.7
    assert r["need"] == pytest.approx(0.107 * 496.1)
    assert r["vat"] == pytest.approx(34.06, abs=0.01)
    assert r["ssc_half"] == pytest.approx(32.38, abs=0.01)
    assert r["child"] == pytest.approx(14.2162 * 1.2)
    assert r["package"] == pytest.approx(r["vat"] + r["ssc_half"] + r["child"])
    assert r["feedback"] == pytest.approx(0.05 * 0.457 * 496.1)
    assert r["net_package"] == pytest.approx(r["package"] - r["feedback"])
    assert r["rate_after"] == pytest.approx(45.7 - r["vat_pt"] - r["ssc_pt"])
    assert r["package_gdp"] == pytest.approx(r["package"] / 6.919)
    assert r["net_demand_now"]["financial"] == pytest.approx((23.9276 - 5.7574) / 6.424)
    assert r["net_demand_now"]["real"] == pytest.approx((13.8562 - 8.9119) / 6.424)
    # 余地を使い切ったとき、党のルールの-5%にちょうど届く
    assert r["net_demand_now"]["financial"] - r["room"]["financial"] / 6.919 == pytest.approx(-5)
    assert r["net_demand_after"] == pytest.approx(r["net_demand_now"]["financial"] - r["net_package"] / 6.919)
    assert r["medical_pt"] == pytest.approx(5 / 4.961)
    assert r["take_home"]["narrow"] == pytest.approx(532_408 / 653_901)
    assert r["years_1000"][5] == pytest.approx(7.55, abs=0.01)
    assert max(r["years_5pct"]) == 1994 and 1990 in r["years_5pct"] and 1991 not in r["years_5pct"]
    assert r["avg_growth_2022_2025"] == pytest.approx(((669.2 / 576.6) ** 0.25 - 1) * 100)
    assert r["rule_deficit"] == pytest.approx(5 + 23.9276 / 6.424 - 5.7574 / 6.424 + 2.5)
    assert r["party_growth"]["rule"] - r["party_growth"]["now"] == pytest.approx(0.2 * (r["net_demand_now"]["financial"] + 5))
    assert r["party_growth"]["rule"] == pytest.approx(5.18)
    assert r["party_growth"]["rule"] - r["party_growth"]["rule_dummy"] == pytest.approx(2.51)
    assert r["party_growth"]["rule"] - r["party_growth"]["rule_no_gap"] == pytest.approx(0.9)


def test_debt_scenarios_use_cabinet_path():
    r = calc.compute()["debt"]
    assert all(p[2026] == pytest.approx(1.876) for p in r.values())
    # 2027年度: 実効金利1.3%、基礎的財政収支+0.2%
    assert r["baseline_3"][2027] == pytest.approx(1.876 * 1.013 / 1.03 - 0.002)
    x = calc.compute()["net_package"] / 691.9
    assert r["package_5"][2027] == pytest.approx(1.876 * 1.013 / 1.05 - 0.002 + x)
    assert r["package_3"][2027] == pytest.approx(1.876 * 1.013 / 1.03 - 0.002 + x)
    d = calc.compute()["rule_deficit"] / 100
    assert r["rule_5"][2027] == pytest.approx(1.876 / 1.05 + d)
    assert r["rule_3"][2027] == pytest.approx(1.876 / 1.03 + d)


def test_results_file_is_current():
    saved = json.loads((calc.HERE / "results.json").read_text())
    assert saved == json.loads(json.dumps(calc.compute()))
