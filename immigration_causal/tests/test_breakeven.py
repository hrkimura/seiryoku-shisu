import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import breakeven as b  # noqa: E402

P = {"ni": 450e12, "workers": 66e6, "m0": 0.035, "s": 0.66, "rpw": 1.6, "cost": None}


def test_borjas_gain_linear_in_m():
    g1 = b.gain_per_resident_borjas(np.array(0.02), -0.3, P)
    g2 = b.gain_per_resident_borjas(np.array(0.04), -0.3, P)
    assert g2 == pytest.approx(2 * g1)
    expect = 0.5 * 0.66 * 0.3 * 0.02 ** 2 * 450e12 / (0.02 * 66e6 * 1.6)
    assert g1 == pytest.approx(expect)
    assert b.gain_per_resident_borjas(np.array(0.02), 0.3, P) == pytest.approx(g1)


def test_ds_gain_matches_at_m0_and_scales():
    g0 = b.gain_per_resident_ds(np.array(0.035), 0.001, P)
    assert g0 == pytest.approx(0.001 * 450e12 / (0.035 * 66e6 * 1.6))
    assert b.gain_per_resident_ds(np.array(0.07), 0.001, P) == pytest.approx(2 * g0)


def test_breakeven():
    assert b.breakeven_m(10.0, 5.0, 0.035) == pytest.approx(0.0175)
    m = b.breakeven_m(2.0, 6.0, 0.03)
    assert b.gain_per_resident_borjas(np.array(m), -0.3, P) / b.gain_per_resident_borjas(np.array(0.03), -0.3, P) == pytest.approx(3.0)


def test_table_consistent():
    t = b.table()
    assert len(t) == 18
    r = t.iloc[4]
    assert r["損益分岐の割合(働き手の%)"] == pytest.approx(100 * b.setup()["m0"] * r["費用(万円/人)"] / r["取り分(万円/人)"])


def test_setup_and_table_match_ledger():
    import ledger
    p = b.setup()
    na = ledger.national_accounts()
    assert p["m0"] == pytest.approx(ledger.FOREIGN_WORKERS / na["workers"])
    assert p["s"] == pytest.approx(na["comp"] / na["ni"])
    assert p["rpw"] == pytest.approx(ledger.FOREIGN_RESIDENTS / ledger.FOREIGN_WORKERS)
    led = {r["項目"]: r for r in ledger.benefits()}["日本人の取り分(移民余剰)"]
    t = b.table().drop_duplicates("日本人の取り分").set_index("日本人の取り分")["取り分(万円/人)"]
    assert t["Borjas e=-0.1"] == pytest.approx(led["低"] / 1e4)
    assert t["Borjas e=-0.3"] == pytest.approx(led["中"] / 1e4)
    assert t["Borjas e=-1.0"] == pytest.approx(led["高"] / 1e4)
    assert t["Doi&Suzuki 0.10%"] == pytest.approx(0.001 * na["ni"] / ledger.FOREIGN_RESIDENTS / 1e4)
    cost = ledger.main().set_index("項目").loc["費用の合計"]
    assert p["cost"]["中"] == pytest.approx(cost["中"])
