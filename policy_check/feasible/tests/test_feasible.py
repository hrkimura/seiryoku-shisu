import re
import json
import unicodedata
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calc as c  # noqa: E402
import compare_parties as p  # noqa: E402
import select_topics as s  # noqa: E402


def test_speed():
    assert c.yearly(20, 50, 6) == 5
    assert c.growth(100, 121, 2) == pytest.approx(10)
    assert c.years_at(100, 121, 10) == pytest.approx(2)


def test_best_step():
    s = {2000: 10, 2001: 13, 2002: 22, 2004: 44, 2005: 41}
    assert c.best_step(s) == 11  # 2年で22なら1年あたり11
    assert c.best_step(s, skip=frozenset({2004})) == 9
    assert c.best_step(s, down=True) == 3
    assert c.best_step({2000: 100, 2001: 150, 2003: 216}, "率") == pytest.approx(50)
    assert c.best_step({2000: 100, 2001: 150, 2003: 216}, "率", since=2003) == pytest.approx(20)
    assert c.best_step({2000: 100, 2001: 150, 2003: 216}, "率", since=2001) == pytest.approx(50)


def test_speeds():
    blank = {"skip": "", "best": "", "best_recent": "", "now_year": "", "now": ""}
    ind = {"幅の例": blank | {"kind": "幅"}, "率の例": blank | {"kind": "率", "best": "20", "best_recent": "5"},
           "減らす例": blank | {"kind": "幅", "now_year": "2021", "now": "30"}, "除く例": blank | {"kind": "幅", "skip": "2001 2002"},
           "エネルギー消費": blank | {"kind": "幅"}}
    series = {"幅の例": {2000: 10, 2001: 20, 2011: 40}, "率の例": {2020: 100}, "減らす例": {2019: 50, 2020: 40}, "除く例": {2000: 0, 2001: 90, 2002: 99, 2003: 100},
              "エネルギー消費": {2000: 10, 2001: 20}}
    goals = [{"indicator": k, "party": "れ", "goal": "x", "target": t, "deadline": d}
             for k, t, d in (("幅の例", "60", "2016"), ("率の例", "121", "2022"), ("減らす例", "0", "2023"), ("除く例", "104", "2005"), ("エネルギー消費", "40", "2003"))]
    a, b, d, e, f = c.speeds(goals, ind, series)
    assert (a["need"], a["best"], a["ratio"], a["recent"]) == (4, 10, 0.4, 2)
    assert a["as_rate"] == pytest.approx(c.growth(40, 60, 5) / 100)
    assert (b["need"], b["best"], b["ratio"], b["recent"], b["as_rate"]) == pytest.approx((10, 20, 0.5, 2, 0.5))
    assert (d["need"], d["best"], d["ratio"], d["as_rate"]) == (15, 10, 1.5, 1.5)
    assert (e["need"], e["best"]) == (2, 1)
    assert f["ratio"] == f["as_rate"] == 1


def test_speeds_uses_kind_and_skip_from_the_table():
    blank = {"best": "", "best_recent": "", "now_year": "", "now": ""}
    ind = {"率": blank | {"kind": "率", "skip": ""}, "幅": blank | {"kind": "幅", "skip": "2002"}}
    series = {"率": {2000: 100, 2001: 150, 2020: 150, 2021: 180}, "幅": {1999: 0, 2000: 0.5, 2001: 1, 2002: 9, 2003: 10}}
    a, b = c.speeds([{"indicator": k, "party": "れ", "goal": "x", "target": t, "deadline": d} for k, t, d in (("率", "216", "2022"), ("幅", "20", "2004"))], ind, series)
    assert (a["need"], a["best"], a["ratio"], a["recent"]) == pytest.approx((20, 50, 0.4, 1))
    assert (b["best"], b["as_rate"]) == (1, 1)
    assert (b["ratio"], b["rebound"]) == (10, 1.25)


def test_percent_cut():
    assert c.percent_cut({2013: 200, 2020: 150}, 200) == {2013: 0, 2020: 25}


def test_compare_parties():
    assert p.between([[1, 1], [4]]) == pytest.approx(6)
    assert p.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}) == pytest.approx({"a": 0.04, "c": 0.09, "b": 0.09, "d": 0.5})
    assert p.holm({"a": 0.9, "b": 0.8}) == {"b": 1, "a": 1}
    # 3件ずつの分け方20通りのうち、実際と同じかそれ以上に離れるのは2通り
    assert p.permutation([[1, 2, 3], [11, 12, 13]]) == pytest.approx(0.1, abs=0.01)
    assert p.permutation([[1, 1], [1, 1]], 50) == 1
    assert p.permutation([[0, 0, 0, 0], [0, 0, 0, 1]], 200) == 1
    assert p.permutation([[0, 0], [1, 1.1]], 2000) < 0.4
    rows = [{"party": q, "ratio": r} for q, r in (("あ", 1), ("あ", 4), ("あ", 0.5), ("い", 2), ("い", 2), ("い", 2), ("う", 9))]
    r = p.compare(rows)
    assert 0 < r["p"] <= 1
    assert (r["n"], r["count"], r["over"]) == (7, {"あ": 3, "い": 3, "う": 1}, {"あ": 1, "い": 3, "う": 1})
    assert r["mean"]["あ"] == pytest.approx(2 ** (1 / 3)) and list(r["pairs"]) == ["あ い"]


def test_vat_loss():
    # 国7.8兆円なら国と地方で10兆円。食料品1%=0.5兆円なら、食料品4兆円、残り6兆円
    assert c.vat_loss(7.8, 0.5, 0, 0) == pytest.approx(10)
    assert c.vat_loss(7.8, 0.5, 5, 5) == pytest.approx(3 + 1.5)
    assert c.vat_loss(7.8, 0.5, 10, 0) == pytest.approx(4)


def test_load(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("name,year,value\na,2000,1.5\na,2001,2\nb,2000,3\n", "utf-8")
    assert c.load(f) == {"a": {2000: 1.5, 2001: 2}, "b": {2000: 3}}


def test_topics():
    t = s.parse("# x\n\nA|れ:c1,c2;共:c3;社:c4\nB|れ:c1;共:c3;社:c4\nC|れ:c1;共:c2,c3,c5\nD|れ:c1;共:c2;社:c3;自:c4")
    assert t["A"] == {"れ": ["c1", "c2"], "共": ["c3"], "社": ["c4"]}
    assert s.ranked(t) == [("D", 4, 4), ("A", 3, 4), ("B", 3, 3), ("C", 2, 4)]
    with pytest.raises(ValueError, match="A が2回"):
        s.parse("A|れ:c1\nA|れ:c2")
    assert s.wrong({"A": {"れ": ["c1", "c2", "c3"]}}, {"c1": "れ", "c2": "共", "c3": "れ"}, {"c1", "c2"}) == ["A れ c2", "A れ c3"]


def test_add():
    t = {"A": {"れ": ["c1"]}}
    row = {"topic": "A", "party": "国", "doc": "d", "quote": "MM%以上"}
    s.add(t, [row, row | {"party": "れ"}], {"d": "比率がMM%以上となる"})
    assert t == {"A": {"れ": ["c1", "d"], "国": ["d"]}}
    with pytest.raises(ValueError, match="d に「40%」がない"):
        s.add(t, [row | {"quote": "40%"}], {"d": "比率がMM%以上"})


def test_within():
    def rows(*v):
        return [{"topic": t, "party": q, "ratio": x} for t, q, x in v]
    # 指標の間の差(1と100)は数えず、1党だけの指標は使わない
    r = p.within(rows(("甲", "あ", 1), ("甲", "い", 1), ("乙", "あ", 100), ("乙", "い", 100), ("丙", "あ", 9), ("丙", "あ", 1)), 50)
    assert r == {"n": 4, "p": 1}
    # 5つの指標のどれでも「あ」が大きい。並べ替えで同じになるのは32通りのうち2通り
    r = p.within(rows(*((t, q, x) for t in "甲乙丙丁戊" for q, x in (("あ", 2), ("い", 1)))), 4000)
    assert r["n"] == 10 and r["p"] == pytest.approx(1 / 16, abs=0.015)


DATED = re.compile(r"20[2-9]\d年|20[2-9]\d-|令和\d+年|\d+年(間)?(以内|で|後|まで|間)|年代|\d+[か個ヶカ]月以内|次の地域|年度(まで|に|前半)")


def test_every_dated_goal_is_measured_or_excluded():
    """数字の約束467件のうち期限のあるものが、goals.csv か dated.csv の片方だけにある。"""
    here = Path(s.__file__).resolve().parent
    sys.path[:0] = [str(here.parent), str(here.parent / "compare")]
    from prepare import load_labels, source
    labels, texts = load_labels(here.parent / "compare" / "labels.txt"), source()
    numeric = [k for k in texts if "G" in labels[k]]
    assert len(numeric) == 467
    goals = c.read("goals.csv")
    party = {k: g["party"] for g in goals for k in g["keys"].split() if k.startswith("c")}
    measured, excluded = set(party), {r["key"] for r in c.read("dated.csv")}
    dated = {k for k in numeric if DATED.search(re.sub(r"\s", "", unicodedata.normalize("NFKC", texts[k]["sentence"])))}
    assert len(dated) == 84
    assert not measured & excluded
    assert dated - measured - excluded == set()
    assert excluded <= dated
    assert {k for k, q in party.items() if texts[k]["party"] != q} == set()
    assert len({(g["indicator"], g["party"], g["deadline"]) for g in goals}) == len(goals)


def test_results_are_up_to_date():
    here, goals = Path(s.__file__).resolve().parent, c.read("goals.csv")
    speed = json.loads((here / "result.json").read_text("utf-8"))["speed"]
    assert [(r["topic"], r["party"], r["goal"]) for r in speed] == [(g["indicator"], g["party"], g["goal"]) for g in goals]
    assert {g["indicator"] for g in goals} == {i["name"] for i in c.read("indicators.csv")}
    assert json.loads((here / "party_result.json").read_text("utf-8"))["全部"]["n"] == len(goals)
