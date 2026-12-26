import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core


@pytest.mark.parametrize("s,ok", [("F", 1), ("FG", 1), ("FGE", 1), ("X", 1), ("U", 1), ("GF", 0), ("", 0), ("XU", 0), ("FX", 0), ("FF", 0)])
def test_valid_label(s, ok):
    assert core.valid_label(s) == bool(ok)


def test_kappa():
    assert core.kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1
    assert core.kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0
    assert core.kappa([True, True, True, False], [True, True, False, False]) == pytest.approx(0.5)
    assert math.isnan(core.kappa([True], [True]))


def test_agreement():
    r = core.agreement({"a": "F", "b": "FG", "c": "X", "d": "G"}, {"a": "F", "b": "G", "c": "X", "d": "G"})
    assert r["n"] == 4 and r["exact"] == 0.75 and r["G"] == 1 and r["F"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        core.agreement({"a": "F"}, {"b": "F"})


@pytest.mark.parametrize("v,kind,lo,hi", [
    ("38", "", 37.5, 38.5), ("45", "", 44.5, 45.5), ("60", "", 55, 65), ("100", "", 95, 105), ("10", "", 9.5, 10.5),
    ("1", "", 0.95, 1.05), ("3.70", "", 3.695, 3.705), ("1200", "", 1150, 1250), ("0.5", "", 0.45, 0.55),
    ("45", "over", 45, 55), ("600", "under", 500, 600)])
def test_accepted(v, kind, lo, hi):
    assert core.accepted(v, kind) == pytest.approx((lo, hi))


def test_accepted_rejects():
    for a in (("0", ""), ("5", "だいたい")):
        with pytest.raises(ValueError):
            core.accepted(*a)


def test_verdict():
    assert core.verdict("38", "", 37.5) == ("合う", pytest.approx(0.5 / 37.5))
    assert core.verdict("38", "", 37.49)[0] == "合わない"
    assert core.verdict("38", "", 38.51)[0] == "合わない"
    assert core.verdict("-2", "", -1.6) == ("合う", pytest.approx(0.25))


def test_bod():
    y = np.array([[1.0, 0.5], [0.5, 1.0], [0.5, 0.5]])
    assert core.bod(y) == pytest.approx([1, 1, 2 / 3])


def test_dominated():
    assert core.dominated(np.array([[1, 1], [1, 0.5], [0.5, 1], [1, 1]])) == [[], [0, 3], [0, 3], []]


def test_ranks():
    assert core.ranks(np.array([3, 1, 3, 2])).tolist() == [1.5, 4, 1.5, 3]
    assert core.ranks(np.array([[1, 2], [2, 1]])).tolist() == [[2, 1], [1, 2]]


def test_smaa():
    r = core.smaa(np.array([[1, 0.0], [0, 1.0], [0, 0]]), np.random.default_rng(0), 4000)
    assert r.shape == (4000, 3) and np.all(r[:, 2] == 3)
    assert np.mean(r[:, 0] == 1) == pytest.approx(0.5, abs=0.03)


def test_indicators():
    assert core.indicators([0.1, 0.2, 5], [1, 0], [1, 1, 0, 0]) == pytest.approx((0.8, 0.5, 0.5))
    assert core.indicators([5], [0], [0]) == (0, 0, 0)


def test_bootstrap_and_stable():
    good = (np.zeros(30), np.ones(30), np.ones(30))
    bad = (np.ones(30), np.zeros(30), np.zeros(30))
    r = core.bootstrap_ranks([good, bad], np.random.default_rng(0), 50)
    assert np.all(r == [1, 2]) and core.stable(r)
    noisy = np.random.default_rng(0).permuted(np.tile(np.arange(1, 11), (500, 1)), axis=1)
    assert not core.stable(noisy)
