import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import goals_agree  # noqa: E402


def test_compare_counts_each_side():
    r = goals_agree.compare({"a": "F", "b": "f", "c": "T", "d": "-", "x": "Tf"}, {"a": "FT", "b": "-", "c": "T", "d": "-"})
    got = {k: (v["n"], v["agree"], v["first"], v["second"]) for k, v in r.items()}
    assert got == {"どちらかあり": (4, 0.75, 3, 2), "前後400字だけ": (4, 1, 2, 2), "財源": (4, 0.75, 2, 1), "工程": (4, 0.75, 1, 2)}
    assert r["前後400字だけ"]["kappa"] == 1 and r["どちらかあり"]["kappa"] == 0.5


def test_compare_rejects_unknown_id():
    with pytest.raises(ValueError):
        goals_agree.compare({"a": "F"}, {"b": "F"})
