import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ledger  # noqa: E402

NA = {"gdp": 600e12, "ni": 450e12, "comp": 300e12, "workers": 66e6}


def test_benefits_formula(monkeypatch):
    monkeypatch.setattr(ledger, "national_accounts", lambda: NA)
    b = {r["項目"]: r for r in ledger.benefits()}
    wage = ledger.FOREIGN_WORKERS * ledger.FOREIGN_MONTHLY_WAGE * 12
    assert b["  うち外国人本人の賃金"]["中"] == pytest.approx(wage / ledger.FOREIGN_RESIDENTS)
    assert b["GDPへの寄与(総額)"]["中"] == pytest.approx(wage / 0.5 / ledger.FOREIGN_RESIDENTS)
    m = ledger.FOREIGN_WORKERS / 66e6
    s = 300 / 450
    for col, e in zip(("低", "中", "高"), (0.1, 0.3, 1.0)):
        assert b["日本人の取り分(移民余剰)"][col] == pytest.approx(0.5 * s * e * m ** 2 * 450e12 / ledger.FOREIGN_RESIDENTS)


def test_costs_items():
    c = {r["項目"]: r for r in ledger.costs()}
    assert c["犯罪の被害(窃盗の被害額で評価)"]["低"] == 0
    assert c["犯罪の被害(窃盗の被害額で評価)"]["中"] == pytest.approx(0.085 * ledger.THEFT_LOSS_PER_CASE)
    assert c["犯罪の被害(窃盗の被害額で評価)"]["高"] == pytest.approx(0.11 * ledger.THEFT_LOSS_PER_CASE * 2)
    assert c["生活保護"]["中"] == pytest.approx(47_332 * 3.7e12 / 1_650_674 / ledger.FOREIGN_RESIDENTS)
    assert c["刑務所(外国人受刑者)"]["中"] == pytest.approx(2_227 * 246_678e6 / 40_451 / ledger.FOREIGN_RESIDENTS)
    assert c["入管の収容・送還"]["高"] == pytest.approx(87_073e6 / ledger.FOREIGN_RESIDENTS)
    assert c["入管の収容・送還"]["低"] < c["入管の収容・送還"]["中"] < c["入管の収容・送還"]["高"]
    assert c["日本語教育(国)"]["低"] == pytest.approx(6.15e8 / ledger.FOREIGN_RESIDENTS)
    assert c["日本語教育(国)"]["中"] == pytest.approx(10e8 / ledger.FOREIGN_RESIDENTS)
    assert c["入管の収容・送還"]["中"] == pytest.approx(7.5e8 / ledger.FOREIGN_RESIDENTS)


def test_main_total_and_kokuho(monkeypatch):
    monkeypatch.setattr(ledger, "national_accounts", lambda: NA)
    d = ledger.main()
    total = d[d["項目"] == "費用の合計"].iloc[0]
    parts = d[(d["区分"] == "費用") & (d["項目"] != "費用の合計")]
    for col in ("低", "中", "高"):
        assert total[col] == pytest.approx(parts[col].sum())
    k = ledger.kokuho()
    assert k["比"] == pytest.approx((1240e8 / 970_000) / (89_268e8 / (970_000 / 0.04)))


def test_national_accounts_units():
    na = ledger.national_accounts()
    assert 5e14 < na["gdp"] < 7e14 and 6e7 < na["workers"] < 7e7
