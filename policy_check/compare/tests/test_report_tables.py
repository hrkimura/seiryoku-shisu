import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import report_tables as t


def party(**k):
    base = dict(claims=0, fit=[], err=[], reasons={}, support=[], support_near=[], funded=[], timed=[], chars=20000, n=10,
                labels=dict(F=1, G=2, E=3, X=4, U=1))
    return {**base, **k}


def data():
    ranks = {"party": ["甲"], "boot": [[1, 2, 4]]}
    d = {"甲": party(claims=5, fit=[True, True, False], err=[0.3, 0.1, 0.0], reasons={"統計なし": 2},
                    support=[True, False], support_near=[False, False], funded=[True, False], timed=[False, False]),
         "乙": party()}
    ci = {"fit": {"甲": [0.2, 0.9]}, "support": {"甲": [0.1, 0.8]}}
    return {"party": d, "ci": ci, "main": ranks, "near_only": {**ranks, "boot": [[2, 3, 5]]}, "one_sided": ranks}


FACTS = [{"key": "c1", "verdict": "合わない", "claim": "38%", "stat": "40", "url": "https://x", "err": "0.05", "asof": "2024年", "note": "注"},
         {"key": "c2", "verdict": "合う", "claim": "2", "stat": "2", "url": "u", "err": "0", "asof": "", "note": ""}]
SRC = {"c1": {"party": "甲", "election": "2025参"}}


def test_build():
    r = t.build(data(), FACTS, SRC)
    assert "| 甲 | 5 | 3 | 67%(2/3) | 20〜90% | 10.0% | 0/2/0 |" in r["事実"]
    assert "| 乙 | 0 | 0 | — | — | — | 0/0/0 |" in r["事実"]
    assert "| 甲 | 2 | 50%(1/2) | 10〜80% | 0%(0/2) | 50%(1/2) | 0%(0/2) |" in r["目標"]
    assert "| 甲 | 20,000 | 10 | 5 | 1 | 2 | 3 | 4 | 1(10%) |" in r["文書"]
    assert "| 甲(2025参) | 38% | [40](https://x) | 5.0% | 2024年 | 注 |" in r["合わない"] and r["合わない"].count("\n") == 2
    assert "| 甲 | 2(1〜4) | 3(2〜5) | 2(1〜4) |" in r["順位"]


def test_build_rejects_stale_result():
    with pytest.raises(ValueError):
        t.build(data(), FACTS[1:], SRC)


def test_median():
    assert t.sorted_median([3, 1, 2]) == 2 and t.sorted_median([4, 1, 2, 3]) == 2.5


def test_fill():
    s = "a\n<!-- 表:x -->\nold\n<!-- /表 -->\nb\n<!-- 表:y -->\n<!-- /表 -->\n"
    out = t.fill(s, {"x": "X", "y": "Y"})
    assert out == "a\n<!-- 表:x -->\nX\n<!-- /表 -->\nb\n<!-- 表:y -->\nY\n<!-- /表 -->\n" and t.fill(out, {"x": "X", "y": "Y"}) == out
    with pytest.raises(ValueError):
        t.fill(s, {"x": "X"})


def test_misses_sorted_by_error_and_percent():
    d = data()
    d["party"]["甲"]["fit"] = [True, False, False]
    small = {**FACTS[0], "claim": "小", "err": "0.01"}
    r = t.build(d, [small, FACTS[0]], SRC)["合わない"]
    assert r.index("38%") < r.index("小")
    assert t.share([True]) == "100%(1/1)" and t.interval([1, 1]) == "100〜100%"
