import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fiscal  # noqa: E402
import ledger  # noqa: E402


def test_income_resident_tax_rate_hand_calc():
    w = 305e4
    kyuyo = w * 0.3 + 8e4
    ss = w * 0.289 / 2
    base = w - kyuyo - ss
    expect = ((base - 48e4) * 0.05 * 1.021 + (base - 43e4) * 0.10 + 5e3) / w
    assert fiscal.income_resident_tax_rate(w) == pytest.approx(expect)
    assert fiscal.income_resident_tax_rate(150e4) < fiscal.income_resident_tax_rate(305e4)
    assert fiscal.income_resident_tax_rate(50e4) == pytest.approx(5e3 / 50e4)


def test_revenue_with_and_without_pension():
    diff = fiscal.per_resident_revenue(True) - fiscal.per_resident_revenue(False)
    assert diff == pytest.approx(fiscal.ANNUAL_WAGE * 0.183 * ledger.FOREIGN_WORKERS / ledger.FOREIGN_RESIDENTS)
    w = fiscal.ANNUAL_WAGE
    r = fiscal.income_resident_tax_rate(w)
    take = w * (1 - r - 0.305 / 2)
    per_worker = w * (0.122 + r) + take * 0.6 * fiscal.CONSUMPTION_TAX
    assert fiscal.per_resident_revenue(False) == pytest.approx(per_worker * ledger.FOREIGN_WORKERS / ledger.FOREIGN_RESIDENTS)


def test_spending_items(monkeypatch):
    fa = pd.DataFrame({"age": [10, 30, 70], "sex": ["男", "女", "男"], "n": [100.0, 100.0, 100.0]})
    monkeypatch.setattr(fiscal, "foreign_age_sex", lambda: fa)
    jp = pd.Series({5: 10e6, 10: 10e6, 15: 10e6, 65: 30e6})
    monkeypatch.setattr(fiscal, "japan_age_pop", lambda: jp)
    s = fiscal.per_resident_spending()
    med = (191.8 + 152.6 + 809.8) * 1e3 * (1 - 0.118) / 3
    assert s["医療(公費+保険)"][1] == pytest.approx(med)
    per_child = fiscal.SCHOOL_SPENDING / (10e6 * 0.8 + 10e6 + 10e6 * 0.6)
    assert s["公立学校"][2] == pytest.approx(per_child / 3)
    assert s["公立学校"][0] == pytest.approx(per_child / 3 * 0.5)
    assert s["年金"][1] == pytest.approx(fiscal.PENSION_TOTAL / 30e6 / 3 * 0.6)
    assert s["福祉その他(生活保護を除く)"][2] == pytest.approx((35.8e12 - 3.7e12) / 123.8e6)


def test_balance_ordering():
    b = fiscal.balance().set_index("収支")
    assert (b["不利"] <= b["中"]).all() and (b["中"] <= b["有利"]).all()
    gap = b.loc["年金保険料を含む", "中"] - b.loc["年金保険料を除く", "中"]
    assert gap == pytest.approx(fiscal.per_resident_revenue(True) - fiscal.per_resident_revenue(False))


def test_japan_age_pop_total():
    assert fiscal.japan_age_pop().sum() == pytest.approx(123_802_000, rel=1e-4)


def test_low_income_kyuyo_kojo_branch():
    w = 175e4
    kyuyo = w * 0.4 - 10e4
    base = w - kyuyo - w * 0.289 / 2
    expect = (max(0, base - 48e4) * 0.05 * 1.021 + max(0, base - 43e4) * 0.10 + 5e3) / w
    assert fiscal.income_resident_tax_rate(w) == pytest.approx(expect)


def test_medical_age_boundaries(monkeypatch):
    fa = pd.DataFrame({"age": [14, 15, 64, 65], "sex": ["男"] * 4, "n": [1.0] * 4})
    monkeypatch.setattr(fiscal, "foreign_age_sex", lambda: fa)
    s = fiscal.per_resident_spending()
    expect = (191.8 + 152.6 + 313.3 + 809.8) * 1e3 * (1 - 0.118) / 4
    assert s["医療(公費+保険)"][1] == pytest.approx(expect)
