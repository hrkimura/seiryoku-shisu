import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import calc as c  # noqa: E402
import select_topics as s  # noqa: E402


def test_speed():
    assert c.yearly(20, 50, 6) == 5
    assert c.growth(100, 121, 2) == pytest.approx(10)
    assert c.years_at(100, 121, 10) == pytest.approx(2)
    assert c.best_step({2000: 1, 2001: 3, 2002: 12, 2004: 90}) == 9
    assert c.best_step({2000: 1, 2001: 3, 2002: 12, 2004: 90}, 2002) == 2


def test_verdict_boundaries():
    assert [c.verdict(n, 2, 4) for n in (2, 2.1, 4, 4.1)] == ["今の速さで届く", "過去最高なら届く", "過去最高なら届く", "前例がない"]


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
