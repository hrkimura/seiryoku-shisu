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


def test_parties_the_article_calls_off_center():
    d = json.loads((HERE / "party_map.json").read_text("utf-8"))
    off = {k: {q for q, v in d[k].items() if abs(v["mean"] - 0.5) > v["half"]} for k in d}
    assert off == {"速さ": {"参政", "自民"}, "財源": {"共産", "自民"}}


def test_result_is_up_to_date():
    d = json.loads((HERE / "party_map.json").read_text("utf-8"))
    assert sum(v["n"] for v in d["財源"].values()) == sum(cost_table.marks(cost_table.load()).values())
    speed = json.loads((HERE / "result.json").read_text("utf-8"))["speed"]
    assert d["速さ"] == m.by_party([(r["party"], r["ratio"]) for r in speed])
