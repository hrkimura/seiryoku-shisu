import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tally as t  # noqa: E402

ROW = "{}|{}|言|果|種|出|文|注"


def raw(**kv):
    return t.parse([ROW.format(k, v) for k, v in kv.items()], 8)


def test_parse_rejects_bad_rows():
    assert raw(c1="弱まる")["c1"] == ["c1", "弱まる", "言", "果", "種", "出", "文", "注"]
    for bad in (["c1|弱まる|x"], [ROW.format("c1", "間違い")], [ROW.format("c1", "弱まる")] * 2):
        with pytest.raises(ValueError):
            t.parse(bad, 8)


def test_merge_applies_override_and_keeps_original():
    r = t.merge(raw(c1="弱まる", c2="変わらない"), {"c1": ["c1", "ひっくり返る", "理由"]}, ["c2", "c1"])
    assert list(r) == ["c2", "c1"]
    assert (r["c1"]["verdict"], r["c1"]["original"], r["c1"]["override_reason"]) == ("ひっくり返る", "弱まる", "理由")
    assert (r["c2"]["verdict"], r["c2"]["original"], r["c2"]["override_reason"], r["c2"]["note"]) == ("変わらない", "変わらない", "", "注")


def test_merge_requires_every_chosen_row():
    for chosen in (["c1"], ["c1", "c2", "c3"]):
        with pytest.raises(ValueError):
            t.merge(raw(c1="弱まる", c2="弱まる"), {}, chosen)
    with pytest.raises(ValueError):
        t.merge(raw(c1="弱まる"), {"c9": ["c9", "弱まる", ""]}, ["c1"])


def test_unseen_lists_only_ocr_rows_not_viewed():
    assert t.unseen(["a", "b", "c"], {"a": "X", "b": "X", "c": "Y"}, {"X"}, {"a"}) == ["b"]


def test_by_party_counts():
    r = t.by_party({"a": {"verdict": "弱まる"}, "b": {"verdict": "弱まる"}, "c": {"verdict": "変わらない"}}, {"a": "P", "b": "P", "c": "Q"})
    assert r["P"] == {"ひっくり返る": 0, "弱まる": 2, "変わらない": 0, "確かめられない": 0} and r["Q"]["変わらない"] == 1


def test_starts_with_decline():
    assert t.starts_with_decline({1: 5.0, 2: 9.0, 3: 7.0, 4: 7.0, 5: 10.0}, 4) == [2]


def test_in_prices_of_scales_old_values_up():
    assert t.in_prices_of({1: 10.0, 2: 30.0}, {1: 50.0, 2: 100.0}, 2) == {1: 20.0, 2: 30.0}


def test_tax_series_is_complete():
    import csv
    read = lambda n: [int(r["year"]) for r in csv.DictReader(open(t.HERE / n))]  # noqa: E731
    assert read("tax_revenue.csv") == read("cpi_fiscal.csv") == list(range(1987, 2024))


def test_kind_counts_counts_each_sentence_once():
    r = t.kind_counts({"a": {"P": "FG"}, "b": {"P": "FF"}, "c": {"Q": "X"}, "d": {"Q": "G"}})
    assert r == {"P": {"F": 2, "G": 1}, "Q": {"F": 0, "G": 1}}


def test_shares_hides_small_totals():
    assert t.shares({"a": 1, "b": 3, "c": 0}, 4) == {"a": 25, "b": 75, "c": 0}
    assert t.shares({"a": 1, "b": 2}, 4) is None
