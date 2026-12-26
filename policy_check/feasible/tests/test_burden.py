import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import burden as b  # noqa: E402
import cost_table  # noqa: E402

MONEY = {"甲": 10.0, "乙": 3.0, "丙": 2.0}


def test_amount():
    assert b.amount("3.72", MONEY) == 3.72
    assert b.amount("甲", MONEY) == 10
    assert b.amount("甲-乙-丙", MONEY) == 5


def test_burden():
    items = [{"party": "あ", "cost": "甲"}, {"party": "あ", "cost": "2"}, {"party": "い", "cost": "乙"}, {"party": "う", "cost": "1"}]
    funds = [{"party": "あ", "amount": "5"}, {"party": "い", "amount": "30"}]
    assert b.burden(items, funds, MONEY) == {"あ": {"cost": 12, "left": 7}, "い": {"cost": 3, "left": 0}, "う": {"cost": 1, "left": 1}}


def test_price_rise():
    assert b.price_rise(30, 1000, 0.01) == pytest.approx(2)
    assert b.price_rise(10, 1000, 0.01) == 0
    assert b.price_rise(5, 1000, 0.01) == 0


def test_items_are_promises_in_the_table():
    """党と約束の組み合わせが費用の表にあり、二重に数えていない。"""
    known = {(r["promise"], p) for r, got in cost_table.cells(cost_table.load()) for p in got}
    used = [(r["item"], r["party"]) for r in b.read("burden.csv")]
    assert set(used) <= known and len(set(used)) == len(used)


def test_every_priced_yearly_promise_is_used_or_explained():
    used = {(r["item"], r["party"]) for r in b.read("burden.csv")}
    left_out = {(r["promise"], p) for r, got in cost_table.cells(cost_table.load()) for p in got
                if r["cost"] != "計算していない"} - used
    # 速さを測れず図に載せない党
    left_out = {(i, p) for i, p in left_out if p not in ("社民", "中道", "保守")}
    assert left_out == {("消費税を一律5%", "れいわ"),  # 廃止までの段階
                        ("食料品だけ0%", "維新"),  # 8%までの段階
                        ("全員に10万円", "れいわ"), ("全員に2万円(取りやめ)", "立憲"), ("全員に2万円(取りやめ)", "自民"),
                        ("全員に2万円(取りやめ)", "公明"),  # 1回限り
                        ("自給率のために10兆円規模", "参政")}  # 年か総額か不明


def test_result_is_up_to_date():
    d = json.loads((HERE / "burden.json").read_text("utf-8"))
    money = json.loads((HERE / "result.json").read_text("utf-8"))["money"]
    assert d["parties"] == b.burden(b.read("burden.csv"), b.read("written_funds.csv"), money)


def test_article_numbers():
    text = (HERE.parents[1] / "notes" / "policy00b_feasible_draft.md").read_text("utf-8")
    p = json.loads((HERE / "burden.json").read_text("utf-8"))["parties"]
    a, r = p["参政"]["left"], p["れいわ"]["left"]
    for t in (f"参政の約{a:.0f}兆円とれいわの約{r:.0f}兆円", f"年に約{a / 1.2285:.0f}万円と約{r / 1.2285:.0f}万円",
              f"参政で約{b.price_rise(a):.1f}%、れいわで約{b.price_rise(r):.1f}%",
              f"約{b.price_rise(a + b.DEFICIT):.1f}%と約{b.price_rise(r + b.DEFICIT):.1f}%", f"引いて約{p['国民']['left']:.0f}兆円で、線とほぼ同じ",
              f"信じなければ約{p['共産']['cost']:.0f}兆円"):
        assert t in text, t
