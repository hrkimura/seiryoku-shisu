"""結果を見た後に足した確認(4): 一部の県で決まっていないか、県の業種の構成で説明できないか(2026-12-04)。

式は1節の「2014年の犯罪率×年」の操作変数の推定。
- 県を1つずつ除く、大都市の6都府県(東京・大阪・愛知・神奈川・埼玉・千葉)を除く
- 2015年国勢調査の業種別の就業者の割合×年を足す(製造業だけ、6業種)
- 2014年の人口で重みをつける(市区町村の推定との違いが、県を同じ重さで数えることから来ていないか)
"""
from __future__ import annotations

import pandas as pd

import crime_analysis as ca
from crime_robust import add_controls
from estimate import tsls

BIG = [13, 27, 23, 14, 11, 12]
SIX = ["製造業", "建設業", "卸売業、小売業", "宿泊業、飲食サービス業", "医療、福祉", "情報通信業"]


def industry_controls(d: pd.DataFrame, shares: pd.DataFrame, sectors: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """業種の割合(県で固定)×年のダミー。最初の年は基準なので作らない。"""
    years = sorted(d["year"].unique())[1:]
    cols = {}
    for s in sectors:
        for t in years:
            cols[f"ind_{s}_{t}"] = d["pref"].map(shares[s]) * (d["year"] == t)
    return pd.concat([d, pd.DataFrame(cols, index=d.index)], axis=1), list(cols)


def leave_one_out(d: pd.DataFrame, k: str, ctrl: list[str]) -> pd.DataFrame:
    rows = []
    for p in sorted(d["pref"].unique()):
        t = d[d["pref"] != p]
        f = tsls(t, f"y_{k}", "fshare", "pred_share", [c for c in ctrl if not t[c].eq(0).all()])
        rows.append({"除いた県": p, "係数": f.coef, "下": f.ci[0], "上": f.ci[1]})
    return pd.DataFrame(rows)


def run(d: pd.DataFrame, shares: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d, ctrl = add_controls(d)
    d["w_pop14"] = d["pref"].map(d[d["year"] == 2014].set_index("pref")["pop"])
    shares = shares.div(shares.sum(axis=1), axis=0)
    d, manu = industry_controls(d, shares, ["製造業"])
    d, others = industry_controls(d, shares, [s for s in SIX if s != "製造業"])
    six = manu + others
    rows, loo = [], []
    for k in ("total", "theft", "nontheft"):
        for name, t, c, w in (("基準", d, ctrl[k], None),
                              ("大都市の6都府県を除く", d[~d["pref"].isin(BIG)], ctrl[k], None),
                              ("+製造業×年", d, ctrl[k] + manu, None),
                              ("+6業種×年", d, ctrl[k] + six, None),
                              ("2014年の人口で重みづけ", d, ctrl[k], "w_pop14")):
            f = tsls(t, f"y_{k}", "fshare", "pred_share", c, weight=w)
            rows.append({"結果": k, "式": name, "係数": f.coef, "下": f.ci[0], "上": f.ci[1], "F": f.first_stage_f})
        loo.append(leave_one_out(d, k, ctrl[k]).assign(結果=k))
    return pd.DataFrame(rows), pd.concat(loo, ignore_index=True)


if __name__ == "__main__":
    import industry_shiftshare as iss

    r, loo = run(pd.read_csv(ca.OUT / "crime_panel.csv"), iss.census_shares())
    r.to_csv(ca.OUT / "crime_robust_extra.csv", index=False)
    loo.to_csv(ca.OUT / "crime_leave_one_out.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.round(3).to_string(index=False))
    print(loo.groupby("結果")[["係数", "下"]].agg(["min", "max"]).round(3))
