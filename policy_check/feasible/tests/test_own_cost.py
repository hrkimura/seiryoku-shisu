import csv
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import own_cost as o  # noqa: E402


def test_raise_wages():
    # 100万人に月1万円なら給与だけで0.12兆円、事業主の保険料が14.1%
    assert o.raise_wages(1_000_000, 10_000) == pytest.approx(0.12 * 1.141)


def test_care_share():
    assert o.care_share(5) == pytest.approx(0.6771)
    assert o.care_share(100) == pytest.approx(13.542)


def test_voucher(monkeypatch):
    monkeypatch.setattr(o, "PUPILS", 1_000_000)
    assert o.voucher(100_000, 0) == pytest.approx(0.01)
    assert o.voucher(0, 100_000) == pytest.approx(0.0255)


def test_jcp_table():
    assert o.jcp_table(16.3) == pytest.approx(30 - 1.3 + 1.3542)
    assert o.jcp_table(17.3) - o.jcp_table(16.3) == pytest.approx(1)


def test_money():
    m = o.money(16.3)
    assert m["介護と保育の月給を10万円増"] == pytest.approx(3.745, abs=0.001)
    assert m["介護の国の負担を25%から50%に"] == pytest.approx(3.3855)
    assert m["体験バウチャー"] == pytest.approx(0.103, abs=0.001)
    assert (m["後期高齢者支援金"], m["0〜2歳の保育"], m["30人学級"]) == (7.5, 0.44, pytest.approx(0.51))
    assert m["共産の表"] == pytest.approx(o.jcp_table(16.3))


def test_every_costed_promise_has_a_source_kind():
    rows = list(csv.DictReader((HERE / "burden.csv").open(encoding="utf-8")))
    used = json.loads((HERE / "result.json").read_text("utf-8"))["money"]
    for r in rows:
        assert (r["kind"] in ("額", "試算")) == bool(r["cost"]), r["item"]
        # 試算と書いた行が、公約の額のままになっていない
        if r["kind"] == "試算":
            assert r["cost"].split("-")[0] in used or r["item"] in ("国民負担率を35%に", "住民税の控除を178万円に", "自動車重量税の廃止",
                                                                    "食料安保の基礎支払", "農地維持支払"), r["item"]
