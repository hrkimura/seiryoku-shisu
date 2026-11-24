"""結果を見た後に足した確認(PLAN.md 参照): 初期の犯罪率×年、地方ブロック×年、県ごとの傾向、韓国・朝鮮を除く操作変数。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import crime_analysis as ca
import panel
from estimate import ols, tsls

BLOCK = {**{p: "北海道東北" for p in range(1, 8)}, **{p: "関東" for p in range(8, 15)},
         **{p: "中部" for p in range(15, 24)}, **{p: "近畿" for p in range(24, 31)},
         **{p: "中国四国" for p in range(31, 40)}, **{p: "九州沖縄" for p in range(40, 48)}}


def add_controls(d: pd.DataFrame, outcomes=("total", "theft", "nontheft")) -> tuple[pd.DataFrame, dict]:
    d = d.copy()
    years = sorted(d["year"].unique())[1:]
    ctrl = {}
    for k in outcomes:
        y0 = d[d["year"] == 2014].set_index("pref")[f"y_{k}"]
        cols = []
        for t in years:
            c = f"c0_{k}_{t}"
            d[c] = d["pref"].map(y0) * (d["year"] == t)
            cols.append(c)
        ctrl[k] = cols
    d["block_year"] = d["pref"].map(BLOCK) + d["year"].astype(str)
    trend = []
    for p in sorted(d["pref"].unique())[1:]:
        c = f"tr_{p}"
        d[c] = (d["pref"] == p) * (d["year"] - 2014)
        trend.append(c)
    ctrl["trend"] = trend
    return d, ctrl


def iv_without(d: pd.DataFrame, drop: list[str]) -> pd.Series:
    f = panel.foreign_panel()
    keep = [g for g in panel.ALL if g not in drop]
    ss = ca.shift_share(f[["pref", "year"] + keep].assign(**{g: 0.0 for g in drop}))
    ss = ss.sort_values(["pref", "year"])
    ss["pred_avg"] = (ss["pred"] + ss.groupby("pref")["pred"].shift(1)) / 2
    pop0 = d.groupby("pref")["pop"].first()
    m = d[["pref", "year"]].merge(ss, on=["pref", "year"], how="left")
    return pd.Series(100 * m["pred_avg"].to_numpy() / m["pref"].map(pop0).to_numpy(), index=d.index), \
        pd.Series(np.log(m["pred_avg"].to_numpy()), index=d.index)


def run(d: pd.DataFrame) -> pd.DataFrame:
    d, ctrl = add_controls(d)
    d["pred_share_nk"], d["log_pred_nk"] = iv_without(d, ["韓国・朝鮮"])
    rows = []
    for k in ("total", "theft", "nontheft"):
        y, lk = f"y_{k}", f"log_{k}"
        specs = {
            "初期の犯罪率×年": dict(controls=ctrl[k]),
            "地方ブロック×年": dict(fe=["pref", "block_year"]),
            "県ごとの傾向": dict(controls=ctrl["trend"]),
            "初期×年+ブロック×年": dict(controls=ctrl[k], fe=["pref", "block_year"]),
        }
        for name, kw in specs.items():
            rows.append(ca._row(name + "(割合1pt)", k, "最小二乗", ols(d, y, "fshare", **kw)))
            rows.append(ca._row(name + "(割合1pt)", k, "操作変数", tsls(d, y, "fshare", "pred_share", **kw)))
            kw2 = dict(kw, controls=kw.get("controls", []) + ["log_pop"])
            rows.append(ca._row(name + "(log-log)", k, "最小二乗", ols(d, lk, "log_for", **kw2)))
            rows.append(ca._row(name + "(log-log)", k, "操作変数", tsls(d, lk, "log_for", "log_pred", **kw2)))
        rows.append(ca._row("韓国・朝鮮を除くIV(割合1pt)", k, "操作変数", tsls(d, y, "fshare", "pred_share_nk")))
        rows.append(ca._row("韓国・朝鮮を除くIV+初期×年(割合1pt)", k, "操作変数",
                            tsls(d, y, "fshare", "pred_share_nk", controls=ctrl[k])))
        rows.append(ca._row("韓国・朝鮮を除くIV(log-log)", k, "操作変数",
                            tsls(d, lk, "log_for", "log_pred_nk", controls=["log_pop"])))
        rows.append(ca._row("韓国・朝鮮を除くIV+初期×年(log-log)", k, "操作変数",
                            tsls(d, lk, "log_for", "log_pred_nk", controls=ctrl[k] + ["log_pop"])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = pd.read_csv(ca.OUT / "crime_panel.csv")
    r = run(d)
    r.to_csv(ca.OUT / "crime_robust.csv", index=False)
    pd.set_option("display.width", 200)
    print(r[r.outcome == "total"].round(3).to_string(index=False))
    print(r[r.outcome != "total"].round(3).to_string(index=False))
