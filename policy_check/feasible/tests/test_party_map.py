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
    assert r == {"あ": {"mean": pytest.approx((0.125 + 0.5) / 2), "n": 2}, "い": {"mean": pytest.approx((0.875 + 0.5) / 2), "n": 2}}


def test_result_is_up_to_date():
    d = json.loads((HERE / "party_map.json").read_text("utf-8"))
    assert sum(v["n"] for v in d["財源"].values()) == sum(cost_table.marks(cost_table.load()).values())
    speed = json.loads((HERE / "result.json").read_text("utf-8"))["speed"]
    assert d["速さ"] == m.by_party([(r["party"], -r["ratio"]) for r in speed])
