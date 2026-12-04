"""外国人の割合が増えた県で、警察の人員や検挙率が特に増えたか(PLAN.md「警察の反応の確認」)。

警察の人員: 総務省「地方公共団体定員管理調査」の都道府県の第1表、警察部門の職員数(各年4月1日)。
検挙率: 警察庁「犯罪統計資料」第3・4表の検挙件数 ÷ 認知件数。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd

import covid_shock
import crime
import crime_robust as cr
from estimate import ols, tsls

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "teiin"
OUT = ROOT / "output"


def pref_code(name) -> int | None:
    if not isinstance(name, str):
        return None
    s = re.sub(r"\s", "", name)
    s = s if s == "北海道" else re.sub(r"[都府県]$", "", s)
    return crime.PREF_CODE.get(s)


def police_staff(path: Path) -> pd.Series:
    """都道府県番号 → 警察部門の職員数。見出しに「警察」とある列を読む(年で列の位置が違う)。"""
    rows = list(openpyxl.load_workbook(path, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True))
    col = next(i for r in rows[:10] for i, c in enumerate(r) if isinstance(c, str) and re.sub(r"\s", "", c) == "警察")
    out = {}
    for r in rows:
        p = pref_code(r[0])
        if p is not None and isinstance(r[col], (int, float)):
            out[p] = r[col]
    if len(out) != 47:
        raise ValueError(f"{path.name}: {len(out)}都道府県しか読めない")
    return pd.Series(out, name="police").sort_index()


def build(panel: pd.DataFrame) -> pd.DataFrame:
    staff = pd.concat([police_staff(RAW / f"pref_{y}.xlsx").rename(y) for y in range(2014, 2026)], axis=1)
    staff = staff.stack().rename("police").reset_index().rename(columns={"level_0": "pref", "level_1": "year"})
    cleared = crime.load_all("cleared").rename(columns={"total": "c_total", "theft": "c_theft", "nontheft": "c_nontheft"})
    d = panel.merge(staff, on=["pref", "year"]).merge(cleared[["pref", "year", "c_total", "c_theft"]], on=["pref", "year"])
    d["y_police"] = np.log(d["police"] / d["pop"] * 1e4)
    for k in ("total", "theft"):
        d[f"y_clear_{k}"] = 100 * d[f"c_{k}"] / d[k]
    return d


OUTCOMES = {"y_police": "警察の人員(人口1万人あたり、log)", "y_clear_total": "検挙率(刑法犯、%)", "y_clear_theft": "検挙率(窃盗、%)"}


def initial_x_year(d: pd.DataFrame, col: str) -> list[str]:
    y0 = d[d["year"] == 2014].set_index("pref")[col]
    cols = []
    for t in sorted(d["year"].unique())[1:]:
        c = f"c0_{col}_{t}"
        d[c] = d["pref"].map(y0) * (d["year"] == t)
        cols.append(c)
    return cols


def run(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, name in OUTCOMES.items():
        ctl = initial_x_year(d, col)
        for spec, c in [("県・年の固定効果", []), ("+2014年の値×年", ctl)]:
            for method, f in [("最小二乗", ols(d, col, "fshare", controls=c)),
                              ("操作変数", tsls(d, col, "fshare", "pred_share", controls=c))]:
                rows.append({"outcome": name, "spec": spec, "method": method, "coef": f.coef, "se": f.se, "n": f.n,
                             "F": f.first_stage_f})
    return pd.DataFrame(rows).assign(lo=lambda r: r.coef - 1.96 * r.se, hi=lambda r: r.coef + 1.96 * r.se)


def covid(d: pd.DataFrame) -> pd.DataFrame:
    """設計1(再開 2021→2025)の形で、警察の人員と検挙率を結果にする。"""
    base = covid_shock.build(d, covid_shock.exposure_counts(), covid_shock.area())["再開 2021→2025"]
    p = d.set_index(["pref", "year"])
    rows = []
    for col, name in OUTCOMES.items():
        diff = (p.xs(2025, level="year")[col] - p.xs(2021, level="year")[col]).rename("dy")
        lv = p.xs(2019, level="year")[col].rename("lv")
        t = base.merge(diff, left_on="pref", right_index=True).merge(lv, left_on="pref", right_index=True)
        f = tsls(t, "dy", "d_fshare", "E", controls=["lv", "log_density"], fe=[])
        rows.append({"outcome": name, "spec": "コロナ後の再開 2021→2025", "method": "操作変数", "coef": f.coef, "se": f.se,
                     "n": f.n, "F": f.first_stage_f})
    return pd.DataFrame(rows).assign(lo=lambda r: r.coef - 1.96 * r.se, hi=lambda r: r.coef + 1.96 * r.se)


def add_cleared_logs(d: pd.DataFrame) -> pd.DataFrame:
    """検挙件数(人口10万人あたり、log)と log(検挙率) = log(検挙件数) − log(認知件数)。"""
    d = d.copy()
    for k in ("total", "theft"):
        d[f"y_cl_{k}"] = np.log(d[f"c_{k}"] / d["pop"] * 1e5)
        d[f"y_lrate_{k}"] = d[f"y_cl_{k}"] - d[f"y_{k}"]
    return d


def decompose(d: pd.DataFrame) -> pd.DataFrame:
    """検挙率の変化を、分母(認知件数)と分子(検挙件数)に分ける。"""
    d = add_cleared_logs(d)
    rows = []
    for k in ("theft", "total"):
        for spec in ("事前の式", "2014年の値×年"):
            for part, col in [("認知件数(分母)", f"y_{k}"), ("検挙件数(分子)", f"y_cl_{k}"), ("検挙率(log)", f"y_lrate_{k}")]:
                c = initial_x_year(d, col) if spec == "2014年の値×年" else []
                f = tsls(d, col, "fshare", "pred_share", controls=c)
                rows.append({"kind": k, "spec": spec, "part": part, "coef": f.coef, "lo": f.ci[0], "hi": f.ci[1]})
    return pd.DataFrame(rows)


def theft_with_police(d: pd.DataFrame) -> pd.DataFrame:
    """窃盗の推定に警察の人員を足しても変わるか(警察が打ち消しているなら、足すと窃盗の係数は大きくなるはず)。"""
    d2, ctrl = cr.add_controls(d)
    rows = []
    for spec, c in [("事前の式", []), ("2014年の犯罪率×年", ctrl["theft"])]:
        for lab, extra in [("元の式", []), ("+警察の人員", ["y_police"])]:
            f = tsls(d2, "y_theft", "fshare", "pred_share", controls=c + extra)
            rows.append({"spec": spec, "variant": lab, "coef": f.coef, "se": f.se, "F": f.first_stage_f})
    return pd.DataFrame(rows).assign(lo=lambda r: r.coef - 1.96 * r.se, hi=lambda r: r.coef + 1.96 * r.se)


if __name__ == "__main__":
    panel = pd.read_csv(OUT / "crime_panel.csv")
    d = build(panel)
    r = pd.concat([run(d), covid(d)], ignore_index=True)
    r.to_csv(OUT / "police_check.csv", index=False)
    t = theft_with_police(d)
    t.to_csv(OUT / "police_theft.csv", index=False)
    decompose(d).to_csv(OUT / "police_decompose.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.groupby("year")[["police", "c_total"]].sum().astype(int).T.to_string(), file=sys.stderr)
    print(r.round(4).to_string(index=False), file=sys.stderr)
    print(t.round(4).to_string(index=False), file=sys.stderr)
