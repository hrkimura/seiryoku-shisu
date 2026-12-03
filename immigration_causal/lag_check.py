"""結果を見た後に足した確認(3): 外国人の増加が何年か遅れて犯罪に表れるか(分布ラグ)。

外国人の割合の当年・1年前・2年前を同時に入れ、累積の効果(係数の和)を見る。
操作変数は、それぞれの年の予想される割合(シフトシェア)。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import crime_analysis as ca
from crime_robust import add_controls
from estimate import cluster_vcov, fe_design


def iv_multi(t: pd.DataFrame, y: str, xs: list[str], zs: list[str], controls: list[str]) -> dict:
    """内生変数が複数の2段階最小二乗。県・年の固定効果、県で群にした頑健な分散。"""
    t = t.dropna(subset=[y] + xs + zs + controls).reset_index(drop=True)
    c = fe_design(t, controls, ["pref", "year"])
    x = np.column_stack([t[xs].to_numpy(float), c])
    z = np.column_stack([t[zs].to_numpy(float), c])
    xhat = z @ np.linalg.lstsq(z, x, rcond=None)[0]
    bread = np.linalg.pinv(xhat.T @ xhat)
    yv = t[y].to_numpy(float)
    b = bread @ xhat.T @ yv
    u = yv - x @ b
    v = cluster_vcov(xhat, u, np.ones(len(t)), t["pref"].to_numpy(), bread)
    k = len(xs)
    return {"b": b[:k], "v": v[:k, :k], "n": len(t)}


def ols_multi(t, y, xs, controls):
    return iv_multi(t, y, xs, xs, controls)


def summarize(fit: dict, lags: int) -> dict:
    s = np.ones(lags + 1)
    cum = float(s @ fit["b"])
    se = float(np.sqrt(s @ fit["v"] @ s))
    row = {"累積": cum, "累積_下": cum - 1.96 * se, "累積_上": cum + 1.96 * se, "n": fit["n"]}
    for j in range(lags + 1):
        row[f"ラグ{j}"] = float(fit["b"][j])
    return row


def run(d: pd.DataFrame, max_lag: int = 2) -> pd.DataFrame:
    d, ctrl = add_controls(d)
    d = d.sort_values(["pref", "year"])
    for j in range(1, max_lag + 1):
        d[f"fshare_l{j}"] = d.groupby("pref")["fshare"].shift(j)
        d[f"pred_l{j}"] = d.groupby("pref")["pred_share"].shift(j)
    rows = []
    for spec, use_c0 in (("事前の式", False), ("2014年の犯罪率×年", True)):
        for k in ("total", "theft", "nontheft"):
            c = ctrl[k] if use_c0 else []
            for lags in (0, max_lag):
                xs = ["fshare"] + [f"fshare_l{j}" for j in range(1, lags + 1)]
                zs = ["pred_share"] + [f"pred_l{j}" for j in range(1, lags + 1)]
                t = d.dropna(subset=[f"fshare_l{max_lag}"])  # 同じ標本で比べる
                for method, fit in (("最小二乗", ols_multi(t, f"y_{k}", xs, c)),
                                    ("操作変数", iv_multi(t, f"y_{k}", xs, zs, c))):
                    rows.append({"式": spec, "結果": k, "方法": method, "ラグ数": lags} | summarize(fit, lags))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = pd.read_csv(ca.OUT / "crime_panel.csv")
    r = run(d)
    r.to_csv(ca.OUT / "crime_lags.csv", index=False)
    pd.set_option("display.width", 220)
    print(r.round(3).to_string(index=False))
