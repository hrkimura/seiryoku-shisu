import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import select_checks as s  # noqa: E402


def test_load_checks_format():
    d = s.load(["c1|0", "", "c2|3|A|印象|条件|理由"])
    assert d["c1"]["score"] == 0 and d["c2"] == {"key": "c2", "score": 3, "type": "A", "impression": "印象", "change": "条件", "why": "理由"}
    for bad in (["c1|0", "c1|0"], ["c1|2"], ["c1|4|A|a|b|c"], ["c1|2|H|a|b|c"], ["c1|0|A|a|b|c"]):
        with pytest.raises(ValueError):
            s.load(bad)


def test_combine_takes_lower_score_and_requires_all():
    a, b = s.load(["c1|3|A|a|b|c", "c2|0"]), s.load(["c1|1|B|a|b|c", "c3|2|C|a|b|c"])
    r = s.combine(a, b, ["c1", "c2", "c3"])
    assert (r["c1"]["score"], r["c1"]["type"], r["c2"]["score"], r["c3"]["score"]) == (1, "B", 0, 2)
    with pytest.raises(ValueError):
        s.combine(a, b, ["c1", "c2", "c3", "c4"])


def test_pick_limits_per_party_and_prefers_high_scores():
    rows = {f"c{i}": {"score": 3 if i < 4 else 2 if i < 10 else 1} for i in range(12)}
    rows["d1"] = {"score": 2}
    got = s.pick(rows, {k: k[0] for k in rows})
    assert {"c0", "c1", "c2", "c3", "d1"} <= set(got) and len(got) == 7
    assert "c10" not in got and got == s.pick(rows, {k: k[0] for k in rows})


def test_pick_takes_highest_scores_whatever_the_key():
    rows = {f"c{i}": {"score": 3 if i >= 6 else 2} for i in range(10)}
    assert {"c6", "c7", "c8", "c9"} <= set(s.pick(rows, dict.fromkeys(rows, "p")))
    for seed in range(5):
        assert set(s.pick(rows, dict.fromkeys(rows, "p"), seed)[:4]) == {"c6", "c7", "c8", "c9"}
