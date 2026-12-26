import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare


def test_load_labels(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("c0001 F\n\nc0002 FG\n", "utf-8")
    assert prepare.load_labels(p) == {"c0001": "F", "c0002": "FG"}
    for bad in ("c1 GF\n", "c1 F\nc1 G\n"):
        p.write_text(bad, "utf-8")
        with pytest.raises(ValueError):
            prepare.load_labels(p)


def test_check_complete():
    prepare.check_complete(["a"], {"a": "F"})
    for labels in ({}, {"a": "F", "b": "F"}):
        with pytest.raises(ValueError):
            prepare.check_complete(["a"], labels)


def test_number():
    assert prepare.number([{"id": "7", "sentence": "x"}, {"id": "2", "sentence": "y"}]) == [
        {"key": "c0001", "id": "7", "sentence": "x"}, {"key": "c0002", "id": "2", "sentence": "y"}]


def test_sample_facts():
    labels = {f"a{i}": "F" for i in range(30)} | {"b1": "FG", "b2": "G"}
    party = {k: k[0] for k in labels}
    s = prepare.sample_facts(labels, party)
    assert len(s) == 21 and "b1" in s and "b2" not in s and s == sorted(s)
    assert s == prepare.sample_facts(labels, party)


def test_around():
    assert prepare.around("あいう消費税5%にかきく", "消費税 5%に", 2) == "いう【消費税5%に】かき"
    assert prepare.around("あ", "い") is None


def test_funding():
    t = "あ" * 20 + "財源A" + "い" * 3 + "財源B" + "う" * 50 + "財源C"
    r = prepare.funding(t, 5)
    assert len(r) == 2 and r[0].count("財源") == 2 and r[1].endswith("財源C")
    assert prepare.funding("なし") == []
