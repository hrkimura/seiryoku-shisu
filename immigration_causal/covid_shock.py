"""コロナの入国停止(2019→2021年)と再開(2021→2025年)を使う長期差分の操作変数推定(PLAN.md の 4-1)。

曝露 E_p = 2019年12月末の(留学+技能実習)÷ 2019年の総人口(%)。入れ替わりの速い在留資格なので、
国境が閉じると減り、開くと増える。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from estimate import ols, tsls

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "output" / "covid_shock.csv"
OUTCOMES = ("theft", "nontheft", "total")
PERIODS = {"停止 2019→2021": (2019, 2021), "再開 2021→2025": (2021, 2025)}
PRE = (2014, 2019)
EXPOSED = ("留学", "技能実習")


def exposure_counts(path: Path = RAW / "zairyu_extra" / "pref_status_2019.xlsx") -> pd.Series:
    """都道府県番号 → 2019年末の(留学+技能実習)の人数。行は総数の次から北海道〜沖縄の順。"""
    d = pd.read_excel(path, header=None)
    head = [str(x).replace("\n", "") for x in d.iloc[3]]
    cols = [i for i, h in enumerate(head) if h.startswith(EXPOSED)]
    body = d.iloc[5:52, cols].apply(pd.to_numeric)
    return pd.Series(body.sum(axis=1).to_numpy(), index=range(1, 48), name="exposed")


def area(path: Path = RAW / "SSDSE-E-2026.csv") -> pd.Series:
    """都道府県番号 → 総面積(km²)。"""
    d = pd.read_csv(path, encoding="cp932", header=None, dtype=str)
    col = d.iloc[0].tolist().index("B1101")
    body = d.iloc[3:]
    body = body[body[0].str.fullmatch(r"R\d{2}000") & (body[0] != "R00000")]
    return pd.Series(pd.to_numeric(body[col]).to_numpy(), index=body[0].str[1:3].astype(int).to_numpy(), name="area")


def long_diff(panel: pd.DataFrame, a: int, b: int) -> pd.DataFrame:
    """a年→b年の差。統制用に a年の水準も付ける。"""
    p = panel.set_index(["pref", "year"])
    cols = ["fshare"] + [f"y_{k}" for k in OUTCOMES]
    d = (p.xs(b, level="year")[cols] - p.xs(a, level="year")[cols]).add_prefix("d_")
    lv = p.xs(a, level="year")[[f"y_{k}" for k in OUTCOMES]].add_prefix("start_")
    return d.join(lv).reset_index()


def build(panel: pd.DataFrame, exposed: pd.Series, area_km2: pd.Series) -> dict[str, pd.DataFrame]:
    p19 = panel[panel["year"] == 2019].set_index("pref")
    p15 = panel[panel["year"] == 2015].set_index("pref")
    base = pd.DataFrame({
        "E": 100 * exposed / p19["pop"],
        "log_density": np.log(p15["pop"] / area_km2),
        **{f"lv19_{k}": p19[f"y_{k}"] for k in OUTCOMES},
    })
    base.index.name = "pref"
    out = {}
    for name, (a, b) in {**PERIODS, "事前 2014→2019": PRE}.items():
        out[name] = long_diff(panel, a, b).merge(base.reset_index(), on="pref")
    return out


def run(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name in PERIODS:
        d = frames[name]
        for k in OUTCOMES:
            ctl = [f"lv19_{k}", "log_density"]
            fs = ols(d, "d_fshare", "E", controls=ctl, fe=[])
            rows.append({"period": name, "outcome": k, "method": "第1段階", "coef": fs.coef, "se": fs.se, "n": fs.n})
            rf = ols(d, f"d_y_{k}", "E", controls=ctl, fe=[])
            rows.append({"period": name, "outcome": k, "method": "誘導形", "coef": rf.coef, "se": rf.se, "n": rf.n})
            iv = tsls(d, f"d_y_{k}", "d_fshare", "E", controls=ctl, fe=[])
            rows.append({"period": name, "outcome": k, "method": "操作変数", "coef": iv.coef, "se": iv.se, "n": iv.n,
                         "F": iv.first_stage_f})
    stacked = pd.concat([frames[n].assign(period=n) for n in PERIODS], ignore_index=True)
    for k in OUTCOMES:
        iv = tsls(stacked, f"d_y_{k}", "d_fshare", "E", controls=[f"lv19_{k}", "log_density"], fe=["period"])
        rows.append({"period": "2期間を重ねる", "outcome": k, "method": "操作変数", "coef": iv.coef, "se": iv.se,
                     "n": iv.n, "F": iv.first_stage_f})
    pre = frames["事前 2014→2019"]
    for k in OUTCOMES:
        # 事前の傾向は、その期間の始まり(2014年)の水準で統制する(2019年の水準は結果そのものに含まれるため)
        rf = ols(pre, f"d_y_{k}", "E", controls=[f"start_y_{k}", "log_density"], fe=[])
        rows.append({"period": "事前 2014→2019", "outcome": k, "method": "誘導形", "coef": rf.coef, "se": rf.se,
                     "n": rf.n})
    r = pd.DataFrame(rows)
    r["lo"], r["hi"] = r["coef"] - 1.96 * r["se"], r["coef"] + 1.96 * r["se"]
    return r


if __name__ == "__main__":
    panel = pd.read_csv(ROOT / "output" / "crime_panel.csv")
    frames = build(panel, exposure_counts(), area())
    r = run(frames)
    r.to_csv(OUT, index=False)
    pd.set_option("display.width", 200)
    print(r.round(4).to_string(index=False), file=sys.stderr)
