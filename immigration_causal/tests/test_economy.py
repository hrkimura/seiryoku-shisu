import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import economy  # noqa: E402


def _sheet(tmp_path):
    rows = [[None] * 6 for _ in range(6)]
    rows[3] = ["都道府県", None, None, "平成23年度", "平成24年度", "平成25年度"]
    rows[4] = [None, None, None, 2011, 2012, 2013]
    for p in range(1, 48):
        rows.append([f"{p:02d}", f"県{p}", None, p * 10.0, p * 10.0 + 1, p * 10.0 + 2])
    rows.append([None, "全県計", None, 1.0, 2.0, 3.0])
    rows.append(["地域ブロック", None, None, None, None, None])
    path = tmp_path / "s.xlsx"
    pd.DataFrame(rows).to_excel(path, header=False, index=False)
    return path


def test_read_soukatu(tmp_path):
    d = economy.read_soukatu(_sheet(tmp_path))
    assert len(d) == 47 * 3
    assert d.set_index(["pref", "year"]).loc[(13, 2012), "v"] == 131.0
    assert set(d["year"]) == {2011, 2012, 2013}


def test_initial_by_year():
    d = pd.DataFrame({"pref": [1, 1, 1, 2, 2, 2], "year": [2014, 2015, 2016] * 2, "y": [1.0, 2, 3, 10, 20, 30]})
    t, cols = economy.initial_by_year(d, "y")
    assert len(cols) == 2
    assert t.loc[(t.pref == 2) & (t.year == 2016), cols[1]].item() == 10.0
    assert t.loc[(t.pref == 2) & (t.year == 2015), cols[1]].item() == 0.0
    assert t.loc[(t.pref == 1) & (t.year == 2015), cols[0]].item() == 1.0
