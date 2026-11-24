import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import crime  # noqa: E402
import crime_analysis as ca  # noqa: E402
import panel  # noqa: E402


def test_crime_national_totals_match_published():
    w = crime.load_all().groupby("year")[["total", "theft"]].sum()
    assert w.loc[2014, "total"] == 1212163
    assert w.loc[2024, "total"] == 737679
    assert w.loc[2015, "theft"] == 807560
    assert len(w) == 12


def test_foreign_panel_totals():
    f = panel.foreign_panel()
    s = f.groupby("year")["total"].sum()
    # 都道府県の和(未定・不詳を除く)は公表の総数よりわずかに小さい
    assert 2_020_000 < s[2012] <= 2_033_656
    assert 3_390_000 < s[2023] <= 3_410_992
    assert (f[panel.ALL].sum(axis=1) - f["total"]).abs().max() < 1e-6
    assert (f[panel.ALL] >= 0).all().all()


def test_population_and_panel():
    d = ca.build()
    assert d["pref"].nunique() == 47 and d["year"].min() == 2014 and d["year"].max() == 2025
    assert d["pop"].groupby(d["year"]).sum()[2025] == pytest.approx(122_973_000, rel=1e-3)
    assert d[["fshare", "pred_share", "y_total"]].notna().all().all()


def test_economy_panel():
    import economy
    d = economy.build()
    assert d["pref"].nunique() == 47 and d["year"].min() == 2014 and d["year"].max() == 2023
    assert d.groupby("year")["pop_k"].sum()[2020] == pytest.approx(126_146_099)
    assert d[["gdp_pc", "gdp_pw", "comp_pe", "fshare", "pred_share"]].notna().all().all()
    r = economy.run(d)
    assert len(r) == 16 and (r["n"] == 470).all()
