import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import yen


def test_load_monthly_skips_header_and_missing(tmp_path):
    f = tmp_path / "a.csv"
    f.write_text("observation_date,X\n2022-12-01,135.5\n2023-01-01,.\n2023-02-01,\n2023-03-01,133\n")
    assert yen.load_monthly(f) == {(2022, 12): 135.5, (2023, 3): 133.0}


def test_quarterly_uses_complete_quarters_only():
    monthly = {(2022, m): float(m) for m in range(1, 13)} | {(2023, 1): 50.0, (2023, 2): 60.0}
    assert yen.quarterly(monthly) == {(2022, 1): 2.0, (2022, 2): 5.0, (2022, 3): 8.0, (2022, 4): 11.0}


@pytest.mark.parametrize("quarter, expected", [
    ((1981, 4), False), ((1982, 1), True), ((1984, 2), True), ((1984, 3), False),
    ((1986, 4), False), ((1987, 1), True), ((2022, 4), True), ((2023, 1), False),
])
def test_party_strong_yen_edges(quarter, expected):
    assert yen.party_strong_yen(*quarter) is expected


@pytest.mark.skipif(not (yen.HERE / "raw" / "fred_rnjpbis.csv").exists(), reason="原資料がない")
def test_article_and_memo_numbers():
    r = yen.compute()
    article = (yen.HERE.parents[1] / "notes" / "policy01_tax_draft.md").read_text()
    for text in (f"夏は{r['reer_1986q3']:.0f}と高い", f"末は{r['reer_2022q4']:.0f}で", f"年{r['bubble_growth']:.0f}%ほど成長"):
        assert text in article, text
    assert r["min_until_2022q4"] == (2022, 4)
    assert (r["quarters"], r["weaker_than_mean"], round(r["reer_mean"], 1)) == (154, 64, 112.9)
    assert round(r["bubble_growth"], 2) == 7.18
