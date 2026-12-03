"""結果を見た後に足した探索: 増えた窃盗はどの手口か(2019→2025、都道府県)。

犯罪統計資料 第6表(重要窃盗犯の都道府県別: 侵入盗・自動車盗・ひったくり・すり)の認知件数を読み、
窃盗の総数(第4表)から引いた残りを「その他の窃盗」(万引き・自転車盗・車上ねらいなど、侵入しない窃盗の大半)とする。
CSV で公表された2020〜2025年版の当年・前年の列から、2019〜2025年の値をとる。
"""
from __future__ import annotations

import csv
import io
import re

import numpy as np
import pandas as pd

import crime_analysis as ca
from crime import PREF_CODE, PREFS
from estimate import ols, tsls

KINDS = ["侵入盗", "自動車盗", "ひったくり", "すり"]


def pref_of_row(r: list[str]) -> str | None:
    """第6表の行から都道府県名(PREFS の表記)を返す。方面別の行や地方の計は None。"""
    if r[0] == "北海道":
        return "北海道" if r[1] == "計" else None
    if r[0] == "東京都" and r[1] == "":
        return "東京"
    name = re.sub(r"[都府県]$", "", r[1])
    return name if name in PREF_CODE and r[1] != "計" else None


def parse_table6(text: str) -> dict[str, dict[str, tuple[int, int]]]:
    """{罪種: {都道府県: (当年, 前年)}}。KINDS の罪種だけを返す。"""
    out: dict[str, dict[str, tuple[int, int]]] = {}
    cur = None
    for r in csv.reader(io.StringIO(text)):
        if r and r[0].startswith("第６表"):
            m = re.search(r"（([^）]+)）\s*$", ",".join(r).rstrip(","))
            cur = m.group(1) if m and m.group(1) in KINDS else None
            if cur:
                out[cur] = {}
            continue
        if r and r[0].startswith("第") and r[0].endswith("表"):
            cur = None
        if cur is None or len(r) < 4:
            continue
        p = pref_of_row(r)
        if p and re.fullmatch(r"-?\d+", r[2].strip()) and re.fullmatch(r"-?\d+", r[3].strip()):
            out[cur][p] = (int(r[2]), int(r[3]))
    for k, v in out.items():
        if len(v) != len(PREFS):
            raise ValueError(f"{k}: {len(v)}都道府県")
    return out


def load(raw_dir) -> pd.DataFrame:
    rows = []
    for y in range(2020, 2026):
        tab = parse_table6((raw_dir / f"{y}.csv").read_text(encoding="utf-8"))
        for k, v in tab.items():
            for p, (cur, prev) in v.items():
                rows.append({"pref": PREF_CODE[p], "year": y, "kind": k, "n": cur})
                if y == 2020:
                    rows.append({"pref": PREF_CODE[p], "year": 2019, "kind": k, "n": prev})
    return pd.DataFrame(rows).pivot_table(index=["pref", "year"], columns="kind", values="n").reset_index()


def estimate(d: pd.DataFrame, a: int = 2019, b: int = 2025) -> pd.DataFrame:
    """長期差分 a→b、外国人の割合1ptあたりの Δlog(件数/人口)。始点の水準を統制、操作変数はシフトシェア。"""
    w = d.set_index(["pref", "year"])
    res = []
    for k in ["theft", "侵入盗", "自動車盗", "ひったくり・すり", "その他の窃盗"]:
        y = np.log((w[k] + 0.5) / w["pop"] * 1e5)
        dd = pd.DataFrame({"dy": y.xs(b, level="year") - y.xs(a, level="year"),
                           "y0": y.xs(a, level="year"),
                           "dx": w["fshare"].xs(b, level="year") - w["fshare"].xs(a, level="year"),
                           "dz": w["pred_share"].xs(b, level="year") - w["pred_share"].xs(a, level="year"),
                           "share0": w[k].xs(a, level="year") / w["theft"].xs(a, level="year")}).reset_index()
        o = ols(dd, "dy", "dx", ["y0"], fe=[])
        f = tsls(dd, "dy", "dx", "dz", ["y0"], fe=[])
        res.append({"手口": k, "2019年の窃盗に占める割合": dd["share0"].mean(),
                    "最小二乗": o.coef, "操作変数": f.coef, "下": f.ci[0], "上": f.ci[1], "F": f.first_stage_f})
    return pd.DataFrame(res)


def build(raw_dir) -> pd.DataFrame:
    d = pd.read_csv(ca.OUT / "crime_panel.csv")
    t = load(raw_dir)
    d = d.merge(t, on=["pref", "year"])
    d["ひったくり・すり"] = d["ひったくり"] + d["すり"]
    d["その他の窃盗"] = d["theft"] - d[KINDS].sum(axis=1)
    return d


if __name__ == "__main__":
    from pathlib import Path

    raw = Path(__file__).resolve().parent / "data" / "raw" / "crime"
    r = estimate(build(raw))
    r.to_csv(ca.OUT / "theft_types.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.round(3).to_string(index=False))
