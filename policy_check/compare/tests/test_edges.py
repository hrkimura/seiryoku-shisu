import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import core
import facts
import prepare
import result


def spread(*widths):
    """各列の5%点と95%点の差が widths になる順位の標本。"""
    return np.linspace(0, 1, 21)[:, None] * np.array(widths) / 0.9


@pytest.mark.parametrize("widths,ok", [((1.9, 1.9, 5), 1), ((1.9, 5, 5), 0), ((2.5, 2.5, 5), 0), ((1, 1, 5, 5), 0),
                                       ((1, 1, 5, 5, 5), 0), ((1, 1, 1, 5, 5), 1)])
def test_stable_boundary(widths, ok):
    assert core.stable(spread(*widths)) == bool(ok)


def test_stable_width_two_counts():
    r = np.array([[1, 1]] * 10 + [[3, 1]] * 10)
    assert core.stable(r)


def test_ranks_ties_on_several_rows():
    assert core.ranks(np.array([[1.0, 1.0, 0.0], [3.0, 2.0, 1.0]])).tolist() == [[1.5, 1.5, 3], [1, 2, 3]]


def test_bootstrap_resamples_whole_set():
    half = np.array([0.0, 1.0] * 200)
    r = core.bootstrap_ranks([(np.full(400, 0.5), half, half), (np.full(5, 0.7), np.full(5, 0.3), np.full(5, 0.3))],
                             np.random.default_rng(1), 200)
    assert r.shape == (200, 2) and (r[:, 0] == 1).mean() > 0.95


def test_verdict_uses_kind():
    assert core.verdict("50", "over", 58)[0] == "合う" and core.verdict("50", "over", 48)[0] == "合わない"
    assert core.verdict("50", "", 58)[0] == "合わない"
    r = facts.build(["c1|50以上|50|over|58|https://x|2024||"], {"c1"})
    assert r[0]["verdict"] == "合う" and r[0]["kind"] == "over"


def test_around_window():
    t = "0123456789"
    assert prepare.around(t, "45", 2) == "23【45】67"
    assert prepare.around(t, "01", 3) == "【01】234"
    assert prepare.around(t, "12", 5) == "0【12】34567"
    assert prepare.around(t, "x") is None


def test_sample_facts_at_cap():
    labels = {f"c{i}": "F" for i in range(5)}
    assert prepare.sample_facts(labels, dict.fromkeys(labels, "甲"), cap=5) == sorted(labels)
    assert len(prepare.sample_facts(labels, dict.fromkeys(labels, "甲"), cap=4)) == 4


def test_write_read(tmp_path):
    p = tmp_path / "a.csv"
    rows = [{"key": "c1", "x": "あ,い"}, {"key": "c2", "x": "う\nえ"}]
    prepare.write(p, rows, ["key", "x"])
    assert prepare.read(p) == rows


def test_check_complete_lists_ids():
    with pytest.raises(ValueError, match="未判定 1 件 .*c2.*対象にない 1 件 .*c9"):
        prepare.check_complete(["c1", "c2"], {"c1": "", "c9": ""})


def test_ranking_pca_is_standardised_and_reproducible():
    d = {k: dict(err=[e] * 5, fit=[1] * a + [0] * (10 - a), support=[1] * 5)
         for k, e, a in (("甲", 0.0, 10), ("乙", 0.1, 8), ("丙", 0.2, 3))}
    r = result.ranking(d)
    y = np.array(r["y"])[:, :2]
    z = (y - y.mean(0)) / y.std(0)
    assert r["pca_share"] == pytest.approx([*(np.linalg.svd(z)[1]**2 / 6), 0], abs=0.002)
    assert np.sum(r["pca"], axis=0) == pytest.approx([0, 0], abs=0.01)
    assert np.shape(r["pca_loadings"]) == (2, 3) and [x[2] for x in r["pca_loadings"]] == [0, 0]
    assert r == result.ranking(d)
