import json
import sys
from pathlib import Path

import pytest  # noqa: F401

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import cost_table  # noqa: E402
import party_map as m  # noqa: E402


def test_percentile():
    assert m.percentile([5, 1, 5, 9]) == [0.5, 0.125, 0.5, 0.875]


def test_by_party():
    r = m.by_party([("あ", 1), ("い", 3), ("あ", 2), ("い", 2)])
    # 党の中のずれはどれも3/16なので、分散は 4×(3/16)²÷(4-2)。4.302653は自由度2のt分布の97.5%点
    half = pytest.approx(4.302653 * (4 * (3 / 16) ** 2 / 2) ** 0.5 / 2 ** 0.5, rel=1e-6)
    assert r == {"あ": {"mean": pytest.approx((0.125 + 0.5) / 2), "n": 2, "half": half},
                 "い": {"mean": pytest.approx((0.875 + 0.5) / 2), "n": 2, "half": half}}


def test_half_width_shrinks_with_the_number_of_promises():
    r = m.by_party([("あ", 1), ("あ", 2), ("あ", 4), ("あ", 5), ("い", 3)])
    assert r["い"]["half"] == pytest.approx(2 * r["あ"]["half"])


def test_compare():
    from scipy.stats import ttest_ind
    # 2党だけなら、ふつうの2標本のt検定と同じ
    x, y = [0.1, 0.2, 0.4], [0.5, 0.9]
    pooled = (sum((v - sum(g) / len(g)) ** 2 for g in (x, y) for v in g) / 3) ** 0.5
    stat = {q: {"mean": sum(g) / len(g), "n": len(g), "half": 3.182446 * pooled / len(g) ** 0.5} for q, g in (("あ", x), ("い", y))}
    p = ttest_ind(x, y).pvalue
    assert m.compare(stat) == {("あ", "い"): (pytest.approx(p, rel=1e-5), pytest.approx(p, rel=1e-5))}
    stat = {q: {"mean": v, "n": 5, "half": 0.1} for q, v in (("あ", 0.0), ("い", 0.12), ("う", 0.31))}
    r = m.compare(stat)
    assert list(r) == [("あ", "う"), ("い", "う"), ("あ", "い")]
    raw = [v[0] for v in r.values()]
    assert [v[1] for v in r.values()] == pytest.approx([3 * raw[0], 2 * raw[1], raw[2]])
    same = m.compare({q: {"mean": 0.5, "n": 5, "half": 0.1} for q in "あいう"})
    assert [v[1] for v in same.values()] == [1, 1, 1]


def test_what_the_article_says_about_pairs():
    d = json.loads((HERE / "party_map.json").read_text("utf-8"))["速さ"]
    r = m.compare(d)
    apart = {k for k in r if abs(d[k[0]]["mean"] - d[k[1]]["mean"]) > m.pair_half(d[k[0]]) + m.pair_half(d[k[1]])}
    assert apart == {k for k, v in r.items() if v[0] < 0.05}
    assert (len(r), len(apart), sum("参政" in k or "自民" in k for k in apart)) == (36, 8, 7)
    assert {k for k, v in r.items() if v[1] < 0.05} == {("参政", "自民")}
    text = (HERE.parents[1] / "notes" / "policy00b_feasible_draft.md").read_text("utf-8")
    assert "36組のうち8組" in text and "7組は参政か自民" in text


def test_result_is_up_to_date():
    d = json.loads((HERE / "party_map.json").read_text("utf-8"))
    assert sum(v["n"] for v in d["財源"].values()) == sum(cost_table.marks(cost_table.load()).values())
    speed = json.loads((HERE / "result.json").read_text("utf-8"))["speed"]
    assert d["速さ"] == m.by_party([(r["party"], r["ratio"]) for r in speed])
