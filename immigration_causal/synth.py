"""外国人が急に増えた市区町村を、同じ県の似た市区町村を組み合わせた比較相手と比べる(合成対照法、PLAN.md の 4-2)。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import muni_analysis as ma

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
MIN_PRE, MIN_POST = 3, 2


def jumps(foreign: pd.DataFrame, pop: pd.Series) -> pd.DataFrame:
    """市区町村×年の外国人の割合の1年の変化(pt)。分母は固定した人口。"""
    f = foreign.pivot(index="code", columns="year", values="foreign").reindex(pop.index)
    share = 100 * f.div(pop, axis=0)
    share.index.name = "code"
    d = share.diff(axis=1).stack().rename("dshare").reset_index()
    return d.dropna()


def far_out(x: pd.Series) -> float:
    """Tukey の far out の境(第3四分位 + 四分位範囲の3倍)。"""
    q1, q3 = x.quantile([0.25, 0.75])
    return q3 + 3 * (q3 - q1)


def treated(jump: pd.DataFrame) -> pd.DataFrame:
    """境を超えた最初の年を起点とする。"""
    cut = far_out(jump["dshare"])
    hit = jump[jump["dshare"] > cut].sort_values("year").groupby("code", as_index=False).first()
    return hit.rename(columns={"year": "t0"}).assign(cut=cut)


def simplex_weights(x0: np.ndarray, x1: np.ndarray) -> np.ndarray:
    """x1(対象の起点前の系列)に x0(候補 × 年)の重み付き和を合わせる。重みは非負で和が1。"""
    n = x0.shape[0]
    obj = lambda w: float(np.sum((x1 - w @ x0) ** 2))
    grad = lambda w: -2 * (x0 @ (x1 - w @ x0))
    res = minimize(obj, np.full(n, 1 / n), jac=grad, method="SLSQP", bounds=[(0, 1)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"maxiter": 500})
    return res.x


def synth_one(y: pd.DataFrame, unit: str, donors: list[str], t0: int) -> dict:
    """y: 市区町村×年の log犯罪率。起点の前で重みを決め、前後の差を返す。"""
    years = [c for c in y.columns if not np.isnan(y.loc[unit, c])]
    pre = [t for t in years if t < t0]
    post = [t for t in years if t >= t0]
    w = simplex_weights(y.loc[donors, pre].to_numpy(), y.loc[unit, pre].to_numpy())
    gap = y.loc[unit, years].to_numpy() - w @ y.loc[donors, years].to_numpy()
    g_pre, g_post = gap[: len(pre)], gap[len(pre):]
    rmspe_pre = float(np.sqrt(np.mean(g_pre ** 2)))
    return {"effect": float(g_post.mean()), "rmspe_pre": rmspe_pre,
            "ratio": float(np.sqrt(np.mean(g_post ** 2))) / max(rmspe_pre, 1e-9), "n_pre": len(pre), "n_post": len(post)}


def run(crime: pd.DataFrame, foreign: pd.DataFrame, pop: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    crime = crime[crime["code"].isin(pop.index) & (crime["crimes"] > 0)]
    y = np.log(crime.pivot(index="code", columns="year", values="crimes").div(pop.reindex(crime["code"].unique()), axis=0))
    pref = pd.Series(y.index.str[:2].astype(int), index=y.index)
    j = jumps(foreign[foreign["code"].isin(y.index)], pop.loc[y.index])
    tr = treated(j)
    share = 100 * foreign.pivot(index="code", columns="year", values="foreign").div(pop, axis=0)
    ever = set(tr["code"])
    rows = []
    for _, t in tr.iterrows():
        u, t0 = t["code"], int(t["t0"])
        cols = list(y.loc[u].dropna().index)
        # 件数0の年(log がとれず欠ける)や、年の抜けがある市区町村は対象にしない
        if len(cols) != cols[-1] - cols[0] + 1:
            continue
        if sum(c < t0 for c in cols) < MIN_PRE or sum(c >= t0 for c in cols) < MIN_POST:
            continue
        donors = [c for c in y.index if pref[c] == pref[u] and c not in ever and not y.loc[c, cols].isna().any()]
        if len(donors) < 2:
            continue
        yy = y[cols]
        r = synth_one(yy, u, donors, t0)
        placebo = [synth_one(yy, dnr, [x for x in donors if x != dnr], t0)["ratio"] for dnr in donors]
        post = [c for c in cols if c >= t0]
        dshare = float(share.loc[u, post].mean() - share.loc[u, t0 - 1]) if t0 - 1 in share.columns else np.nan
        rows.append({"code": u, "pref": pref[u], "t0": t0, "jump": t["dshare"], "dshare_post": dshare, **r,
                     "p": (1 + sum(p >= r["ratio"] for p in placebo)) / (1 + len(placebo)), "donors": len(donors)})
    out = pd.DataFrame(rows)
    return out, tr


def summarize(out: pd.DataFrame) -> pd.Series:
    """全対象の差の平均 ÷ 割合の増加の平均 = 1ptあたり。区間は対象を引き直すブートストラップ。"""
    rng = np.random.default_rng(20261124)
    est = out["effect"].mean() / out["dshare_post"].mean()
    boot = []
    for _ in range(2000):
        s = out.sample(len(out), replace=True, random_state=rng.integers(1 << 31))
        boot.append(s["effect"].mean() / s["dshare_post"].mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return pd.Series({"n": len(out), "effect_mean": out["effect"].mean(), "dshare_mean": out["dshare_post"].mean(),
                      "per_pt": est, "lo": lo, "hi": hi, "share_p_below_0.1": (out["p"] < 0.1).mean()})


if __name__ == "__main__":
    crime = pd.read_csv(OUT / "muni_crime.csv", dtype={"code": str})
    foreign = pd.read_csv(OUT / "muni_foreign.csv", dtype={"code": str})
    pop = ma.juki_city(ROOT / "data" / "raw" / "juki" / "2020_total.xls").set_index("code")["pop"]
    out, tr = run(crime, foreign, pop)
    out.to_csv(OUT / "synth_units.csv", index=False)
    s = summarize(out)
    s.to_csv(OUT / "synth_summary.csv")
    pd.set_option("display.width", 200)
    print("境:", round(tr["cut"].iloc[0], 3), "超えた市区町村:", len(tr), file=sys.stderr)
    print(out.round(3).to_string(index=False), file=sys.stderr)
    print(s.round(4).to_string(), file=sys.stderr)
