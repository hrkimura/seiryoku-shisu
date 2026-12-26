import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import burden as b  # noqa: E402

MONEY = {"甲": 10.0, "乙": 3.0, "丙": 2.0}


def test_amount():
    assert b.amount("3.72", MONEY) == 3.72
    assert b.amount("甲", MONEY) == 10
    assert b.amount("-5", MONEY) == -5
    assert b.amount("甲-乙-丙", MONEY) == 5


def test_burden():
    items = [{"party": "あ", "cost": "甲"}, {"party": "あ", "cost": "2"}, {"party": "い", "cost": "乙"}, {"party": "う", "cost": "1"},
             {"party": "う", "cost": ""}, {"party": "う", "cost": ""}, {"party": "え", "cost": ""}, {"party": "あ", "cost": "-1"}]
    funds = [{"party": "あ", "amount": "5"}, {"party": "い", "amount": "30"}]
    assert b.burden(items, funds, MONEY) == {
        "あ": {"cost": 11, "left": 6, "unknown": 0}, "い": {"cost": 3, "left": 0, "unknown": 0},
        "う": {"cost": 1, "left": 1, "unknown": 2}, "え": {"cost": 0, "left": 0, "unknown": 1}}


def test_feedback():
    # 消費税の分は1ポイントあたりの影響、残りは所得税の割合で縮み、金利は残った赤字に比例する
    def end(vat, rest, year, k):
        n = vat / 3 * b.VAT_POINT[year] / 100 * b.GDP + rest * b.INCOME_TAX[year]
        return n * (1 + k * b.DEBT / b.GDP)
    assert b.feedback(50, 30, 3) == pytest.approx((end(30, 20, 2, 0.04), end(30, 20, 0, 0.146)))
    assert b.feedback(10, 30, 3) == pytest.approx((end(10, 0, 2, 0.04), end(10, 0, 0, 0.146)))
    assert b.feedback(0, 30, 3) == (0, 0)
    assert b.GDP == pytest.approx(689.4, abs=0.1)


def test_price_rise():
    assert b.price_rise(30, 1000, 0.01) == pytest.approx(2)
    assert b.price_rise(10, 1000, 0.01) == 0
    assert b.price_rise(5, 1000, 0.01) == 0


def test_problems():
    items = [{"party": "あ", "ids": "c1 c2"}, {"party": "い", "ids": ""}]
    party = {"c1": "あ", "c2": "あ", "c3": "い"}
    assert b.problems(items, [{"id": "c3", "party": "い"}], party) == []
    assert b.problems(items, [{"id": "c2", "party": "い"}, {"id": "c9", "party": "い"}], party) == [
        "漏れ c3", "二重 c2", "党が違うか対象外 c2", "党が違うか対象外 c9"]


def test_all_467_promises_are_sorted():
    sys.path[:0] = [str(HERE.parent), str(HERE.parent / "compare")]
    from prepare import source
    goals = [ln.split()[0] for ln in (HERE.parent / "compare" / "goals.txt").read_text("utf-8").splitlines() if ln.startswith("c")]
    src = source()
    assert len(goals) == 467
    assert b.problems(b.read("burden.csv"), b.read("outside.csv"), {c: src[c]["party"] for c in goals}) == []


def test_result_is_up_to_date():
    d = json.loads((HERE / "burden.json").read_text("utf-8"))
    money = json.loads((HERE / "result.json").read_text("utf-8"))["money"]
    assert {p: {k: x for k, x in v.items() if k != "feedback"} for p, v in d["parties"].items()} == b.burden(b.read("burden.csv"), b.read("written_funds.csv"), money)


def test_article_numbers():
    text = (HERE.parents[1] / "notes" / "policy00b_feasible_draft.md").read_text("utf-8")
    p = json.loads((HERE / "burden.json").read_text("utf-8"))["parties"]
    a, r = p["参政"]["left"], p["れいわ"]["left"]
    for t in (f"参政の約{a:.0f}兆円とれいわの約{r:.0f}兆円", f"年に約{a / 1.2285:.0f}万円と約{r / 1.2285:.0f}万円",
              f"参政で約{b.price_rise(a):.1f}%、れいわで約{b.price_rise(r):.1f}%",
              f"約{b.price_rise(a + b.DEFICIT):.1f}%と約{b.price_rise(r + b.DEFICIT):.1f}%",
              f"国民は約{p['国民']['left']:.0f}兆円、みらいは約{p['みらい']['left']:.0f}兆円", f"信じなければ約{p['共産']['cost']:.0f}兆円",
              "れいわ{unknown}、".format(**p["れいわ"]), "国民{unknown}、".format(**p["国民"]), "自民{unknown}、".format(**p["自民"]),
              "参政{unknown}など".format(**p["参政"])):
        assert t in text, t
    (a1, a2), (r1, r2) = p["参政"]["feedback"], p["れいわ"]["feedback"]
    assert f"参政は約{a1:.0f}〜{a2:.0f}兆円、れいわは約{r1:.0f}〜{r2:.0f}兆円" in text
    line = b.DEBT * b.POTENTIAL_GROWTH
    # 本文の「線の上か下かは、どの党も変わりません」
    assert all((v["left"] < line) == (e < line) for v in p.values() for e in v["feedback"])
    assert {q for q, v in p.items() if v["left"] < line} == {"立憲", "維新", "自民", "公明", "共産", "中道", "保守"}
