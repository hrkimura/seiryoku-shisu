import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import facts
import merged
import result


def test_load_goals():
    assert result.load_goals(["# x", "", "c1 -", "c2 Tf"]) == {"c1": "-", "c2": "Tf"}
    for bad in (["c1 Z"], ["c1 F", "c1 T"]):
        with pytest.raises(ValueError):
            result.load_goals(bad)


@pytest.mark.parametrize("v,k,s,ok", [("50", "over", 78, 1), ("50", "over", 50, 1), ("50", "over", 49.9, 0),
                                      ("50", "under", 10, 1), ("50", "under", 50, 1), ("50", "under", 51, 0),
                                      ("38", "", 37.6, 1), ("38", "", 40, 0)])
def test_one_sided(v, k, s, ok):
    assert result.one_sided(v, k, s) == bool(ok)


def row(key, value="38", stat="38", verdict="合う", err="0.0", reason="", kind=""):
    return dict(key=key, value=value, kind=kind, stat=stat, verdict=verdict, err=err, reason=reason)


def test_by_party():
    party = {"a": "甲", "b": "甲", "c": "乙", "d": "甲", "e": "甲", "f": "甲"}
    labels = {"a": "FG", "b": "U", "c": "G", "d": "G", "e": "G", "f": "GE"}
    fs = [row("a"), row("a", "50", "78", "合わない", "0.36", kind="over"), row("a", stat="", verdict="判定できない", err="", reason="統計なし")]
    d = result.by_party(party, labels, fs, {"a": "-", "c": "F", "d": "f", "e": "T", "f": "Tf"})
    a = d["甲"]
    assert list(d) == ["乙", "甲"] and a["n"] == 5 and a["claims"] == 3 and a["reasons"] == {"統計なし": 1}
    assert a["labels"] == {"F": 1, "G": 4, "E": 1, "X": 0, "U": 1}
    assert a["err"] == [0.0, 0.36] and a["fit"] == [True, False] and a["fit_one_sided"] == [True, True]
    assert a["support"] == [False, True, True, True] and a["support_near"] == [False, False, True, True]
    assert a["funded"] == [False, True, False, True] and a["timed"] == [False, False, True, True]
    assert d["乙"]["support_near"] == [True] and d["乙"]["funded"] == [True] and d["乙"]["claims"] == 0


def party(err, fit, sup):
    return dict(err=err, fit=fit, support=sup)


def test_eligible():
    d = {"甲": party([0] * 5, [1] * 5, [1] * 5), "乙": party([0] * 4, [1] * 4, [1] * 5), "丙": party([0] * 5, [1] * 5, [1] * 4)}
    assert result.eligible(d) == ["甲"]


def test_ranking():
    d = {"甲": party([0.0] * 6, [1] * 6, [1] * 6), "乙": party([0.5] * 6, [0, 0, 0, 1, 1, 1], [0, 0, 0, 1, 1, 1]),
         "丙": party([0.9] * 6, [0] * 6, [0] * 6), "丁": party([0.0], [1], [1])}
    r = result.ranking(d)
    assert r["party"] == ["甲", "乙", "丙"] and r["y"] == [[1, 1, 1], [0.5, 0.5, 0.5], [0.1, 0, 0]]
    assert r["bod"] == pytest.approx([1, 0.5, 0.1])
    assert r["dominated_by"] == [[], ["甲"], ["甲", "乙"]]
    assert r["smaa"] == [[1, 1, 1], [2, 2, 2], [3, 3, 3]] and r["smaa_first"] == [1, 0, 0]
    assert r["stable"] and r["boot"][0] == [1, 1, 1]
    assert sum(r["pca_share"]) == pytest.approx(1, abs=0.01) and len(r["pca"]) == 3
    assert np.ptp([p[0] for p in r["pca"]]) > np.ptp([p[1] for p in r["pca"]])


def test_ranking_uses_named_columns():
    d = {k: dict(err=[0.0] * 5, fit=[1] * 5, support=[1] * 5, other=[v] * 5) for k, v in (("甲", 0), ("乙", 1))}
    assert result.ranking(d, support="other")["y"] == [[1, 1, 0], [1, 1, 1]]
    assert result.ranking(d, fit="other")["y"] == [[1, 0, 1], [1, 1, 1]]


def test_wilson():
    assert result.wilson(5, 10) == pytest.approx((0.269, 0.731), abs=0.001)
    assert result.wilson(10, 10) == pytest.approx((0.787, 1.0), abs=0.001)
    assert result.wilson(1, 4) == pytest.approx((0.0579, 0.6438), abs=0.0006)


def test_ratio_ranges():
    r = result.ratio_ranges({"甲": {"x": [True] * 5 + [False] * 5}, "乙": {"x": []}}, "x")
    assert r == {"甲": result.wilson(5, 10)}


GOOD = "c1|自給率38%|38||38.2|https://x|2023年度||注"


def test_facts_build():
    rows = facts.build(["# 説明", "", GOOD, "c1|50以上|50|over|78|https://x|2024年||", "c2|不明|3|||||統計なし|"], {"c1", "c2"})
    assert [(r["key"], r["n"], r["verdict"], r["reason"]) for r in rows] == [
        ("c1", 1, "合う", ""), ("c1", 2, "合わない", ""), ("c2", 1, "判定できない", "統計なし")]
    assert rows[0]["err"] == f"{0.2 / 38.2:.6f}" and rows[2]["err"] == "" and rows[0]["url"] == "https://x"
    assert list(rows[0]) == facts.COLS and rows[0]["note"] == "注" and rows[0]["asof"] == "2023年度"


@pytest.mark.parametrize("lines,sample,msg", [
    (["c1|a|1"], {"c1"}, "列の数"), ([GOOD], {"c2"}, "標本にない"), ([GOOD] * 4, {"c1"}, "4つ以上"),
    (["c1|a|38||38|https://x|2023|統計なし|"], {"c1"}, "どちらか一方"),
    (["c1|a|38||||||"], {"c1"}, "どちらか一方"), (["c1|a|38||38||2023||"], {"c1"}, "出典か時点"),
    (["c1|a|38||38|https://x|||"], {"c1"}, "出典か時点"), (["c1|a|38|||||わからない|"], {"c1"}, "理由が"),
    ([GOOD], {"c1", "c2"}, "照合していない")])
def test_facts_build_rejects(lines, sample, msg):
    with pytest.raises(ValueError, match=msg):
        facts.build(lines, sample)


def test_facts_three_claims_allowed():
    assert len(facts.build([GOOD] * 3, {"c1"})) == 3


def test_merge():
    t = "0123456789abcdefghij"
    assert merged.merge(t, {"x": (5, 7)}, 2) == ["34[x>56<]78"]
    assert merged.merge(t, {"x": (5, 7), "y": (9, 10)}, 2) == ["34[x>56<]78[y>9<]ab"]
    assert merged.merge(t, {"y": (15, 16), "x": (2, 3)}, 2) == ["01[x>2<]34", "de[y>f<]gh"]
    assert merged.merge(t, {"x": (0, 1), "y": (19, 20)}, 3) == ["[x>0<]123", "ghi[y>j<]"]
    assert merged.merge(t, {"x": (5, 7), "y": (7, 8)}, 1) == ["4[x>56<][y>7<]8"]
    assert merged.merge(t, {"x": (5, 15), "y": (6, 7)}, 1) == ["4[x>5[y>6<]789abcde<]f"]
