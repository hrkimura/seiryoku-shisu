import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import theft_types as tt  # noqa: E402
from crime import PREF_CODE, PREFS  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "crime"


def _rows_for(kind_values: dict[str, int]) -> list[str]:
    """第6表の1区分を、実際のCSVと同じ行の形(北海道は方面別+計、東京都は単独、他は地方+県名)で作る。"""
    lines = ['総数,,999,999,0']
    for p in PREFS:
        v = kind_values[p]
        if p == "北海道":
            lines += [f"北海道,計,{v},{v + 1},-1", f"北海道,札幌方面,{v * 9},0,0"]
        elif p == "東京":
            lines.append(f"東京都,,{v},{v + 1},-1")
        else:
            suffix = "府" if p in ("大阪", "京都") else "県"
            lines.append(f"関東,{p}{suffix},{v},{v + 1},-1")
    lines.append("関東,計,77777,0,0")
    return lines


def _table(kinds: list[str], year_shift: int = 0) -> str:
    out = []
    for i, k in enumerate(kinds):
        out.append(f"第６表,,,重要犯罪・重要窃盗犯　都道府県別　認知・検挙件数　（{k}）,,,")
        out.append(",都道府県,\"2025年\n1～12月\",\"2024年\n1～12月\",増減")
        out += _rows_for({p: 10 * (i + 1) + PREF_CODE[p] + 1000 * year_shift for p in PREFS})
    out.append("第７表,,重要犯罪及び詐欺,,")
    out.append("関東,茨城県,5,5,0")
    return "\n".join(out) + "\n"


def test_pref_of_row():
    assert tt.pref_of_row(["北海道", "計", "1", "2"]) == "北海道"
    assert tt.pref_of_row(["北海道", "札幌方面", "1", "2"]) is None
    assert tt.pref_of_row(["東京都", "", "1", "2"]) == "東京"
    assert tt.pref_of_row(["関東", "茨城県", "1", "2"]) == "茨城"
    assert tt.pref_of_row(["近畿", "大阪府", "1", "2"]) == "大阪"
    assert tt.pref_of_row(["近畿", "京都府", "1", "2"]) == "京都"
    assert tt.pref_of_row(["関東", "計", "1", "2"]) is None
    assert tt.pref_of_row(["総数", "", "1", "2"]) is None


def test_parse_table6_keeps_only_target_kinds_and_all_prefs():
    text = _table(["重要窃盗犯総数", "侵入盗", "侵入盗－住宅対象", "自動車盗", "ひったくり", "すり"])
    out = tt.parse_table6(text)
    assert set(out) == {"侵入盗", "自動車盗", "ひったくり", "すり"}
    assert out["侵入盗"]["北海道"] == (21, 22)
    assert out["侵入盗"]["東京"] == (20 + 13, 20 + 14)
    assert out["自動車盗"]["沖縄"] == (40 + 47, 40 + 48)
    assert out["すり"]["大阪"] == (60 + 27, 60 + 28)
    assert all(len(v) == 47 for v in out.values())
    assert out["すり"]["茨城"] == (60 + 8, 60 + 9)  # 第7表の行で上書きされない


def test_parse_table6_rejects_missing_prefecture():
    text = _table(["侵入盗"]).replace("関東,沖縄県", "関東,XX県")
    with pytest.raises(ValueError):
        tt.parse_table6(text)


def test_load_takes_previous_year_only_from_2020(tmp_path):
    for y in range(2020, 2026):
        (tmp_path / f"{y}.csv").write_text(_table(tt.KINDS, y - 2020), encoding="utf-8")
    d = tt.load(tmp_path)
    assert sorted(d["year"].unique()) == list(range(2019, 2026))
    assert len(d) == 47 * 7
    r19 = d[(d["year"] == 2019) & (d["pref"] == 13)].iloc[0]
    r21 = d[(d["year"] == 2021) & (d["pref"] == 13)].iloc[0]
    assert r19["侵入盗"] == 10 + 14  # 2020年版の前年の列
    assert r21["侵入盗"] == 10 + 13 + 1000  # 2021年版の当年の列(2021年版の前年の列は使わない)
    r20 = d[(d["year"] == 2020) & (d["pref"] == 13)].iloc[0]
    assert r20["侵入盗"] == 10 + 13


@pytest.mark.skipif(not (RAW / "2025.csv").exists(), reason="生データなし")
def test_real_data_matches_published_national_totals():
    d = tt.load(RAW)
    tot = d.groupby("year")[tt.KINDS].sum()
    # 警察庁「犯罪統計資料」2023年1～12月の全国の認知件数
    assert tot.loc[2023, "自動車盗"] == 5762
    assert tot.loc[2023, "侵入盗"] == 44228


def test_estimate_recovers_known_effect():
    rng = np.random.default_rng(0)
    rows = []
    for p in range(1, 48):
        z0, dz = rng.uniform(1, 3), rng.uniform(0, 2)
        dx = dz + rng.normal(0, 0.1)
        for y, x, zz in ((2019, z0, z0), (2025, z0 + dx, z0 + dz)):
            base = {"pref": p, "year": y, "fshare": x, "pred_share": zz, "pop": 1e6 * rng.uniform(0.5, 2)}
            eff = {"侵入盗": 0.0, "自動車盗": 0.5, "ひったくり・すり": 0.0, "その他の窃盗": 0.2}
            for k, b in eff.items():
                base[k] = base["pop"] / 1e3 * np.exp(b * (x - z0)) * rng.uniform(0.98, 1.02)
            base["theft"] = sum(base[k] for k in eff)
            rows.append(base)
    r = tt.estimate(pd.DataFrame(rows)).set_index("手口")
    assert r.loc["自動車盗", "操作変数"] == pytest.approx(0.5, abs=0.05)
    assert r.loc["その他の窃盗", "操作変数"] == pytest.approx(0.2, abs=0.05)
    assert r.loc["侵入盗", "操作変数"] == pytest.approx(0.0, abs=0.05)
    assert r.loc["theft", "2019年の窃盗に占める割合"] == pytest.approx(1.0)
    assert r.loc["自動車盗", "2019年の窃盗に占める割合"] == pytest.approx(0.25, abs=0.01)
    assert (r["下"] < r["操作変数"]).all() and (r["操作変数"] < r["上"]).all()
    assert list(r.columns) == ["2019年の窃盗に占める割合", "最小二乗", "操作変数", "下", "上", "F"]


def test_estimate_matches_direct_long_difference():
    from estimate import ols, tsls
    rng = np.random.default_rng(5)
    rows = []
    for p in range(1, 48):
        for y in (2019, 2025):
            r = {"pref": p, "year": y, "fshare": rng.uniform(1, 4), "pred_share": rng.uniform(1, 4),
                 "pop": rng.uniform(1e5, 1e7)}
            for k in ("侵入盗", "自動車盗", "ひったくり・すり", "その他の窃盗"):
                r[k] = rng.uniform(10, 1000)
            r["theft"] = r["侵入盗"] + r["自動車盗"] + r["ひったくり・すり"] + r["その他の窃盗"]
            rows.append(r)
    d = pd.DataFrame(rows)
    w = d.set_index(["pref", "year"])
    lr = np.log((w["自動車盗"] + 0.5) / w["pop"] * 1e5)
    dd = pd.DataFrame({"dy": lr.xs(2025, level="year") - lr.xs(2019, level="year"), "y0": lr.xs(2019, level="year"),
                       "dx": w["fshare"].xs(2025, level="year") - w["fshare"].xs(2019, level="year"),
                       "dz": w["pred_share"].xs(2025, level="year") - w["pred_share"].xs(2019, level="year")}).reset_index()
    want_iv, want_ols = tsls(dd, "dy", "dx", "dz", ["y0"], fe=[]), ols(dd, "dy", "dx", ["y0"], fe=[])
    got = tt.estimate(d).set_index("手口").loc["自動車盗"]
    assert got["操作変数"] == pytest.approx(want_iv.coef, abs=1e-10)
    assert got["最小二乗"] == pytest.approx(want_ols.coef, abs=1e-10)
    assert got["F"] == pytest.approx(want_iv.first_stage_f, rel=1e-10)


def test_build_derives_other_theft(monkeypatch, tmp_path):
    panel = pd.DataFrame({"pref": [1, 1], "year": [2019, 2025], "theft": [100, 120]})
    types = pd.DataFrame({"pref": [1, 1], "year": [2019, 2025], "侵入盗": [10, 12], "自動車盗": [1, 2],
                          "ひったくり": [2, 1], "すり": [3, 4]})
    monkeypatch.setattr(tt.pd, "read_csv", lambda *_a, **_k: panel)
    monkeypatch.setattr(tt, "load", lambda _raw: types)
    d = tt.build(tmp_path)
    assert list(d["ひったくり・すり"]) == [5, 5]
    assert list(d["その他の窃盗"]) == [100 - 16, 120 - 19]
