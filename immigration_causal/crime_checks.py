"""結果を見た後に足した確認(2): 外国人延べ宿泊者数(観光)の統制と、先の年の割合(リード)の検定。"""
from __future__ import annotations

import numpy as np
import pandas as pd

import crime_analysis as ca
import panel
from crime_robust import add_controls
from estimate import ols, tsls


def tourism() -> pd.DataFrame:
    b = pd.read_csv(panel.RAW / "SSDSE-B-2026.csv", encoding="cp932", skiprows=[1])
    return pd.DataFrame({"pref": b["Code"].str[1:3].astype(int), "year": b["SSDSE-B-2026"].astype(int),
                         "log_fguest": np.log(b["G7102"].astype(float) + 1)})


def run(d: pd.DataFrame) -> pd.DataFrame:
    d, ctrl = add_controls(d)
    d = d.merge(tourism(), on=["pref", "year"], how="left")
    d = d.sort_values(["pref", "year"])
    d["fshare_lead2"] = d.groupby("pref")["fshare"].shift(-2)
    d["pred_lead2"] = d.groupby("pref")["pred_share"].shift(-2)
    rows = []
    to23 = d[d["year"] <= 2023]
    for k in ("total", "theft", "nontheft"):
        y = f"y_{k}"
        for name, t, c in (("2014-2023(比較用)", to23, ctrl[k]),
                           ("2014-2023+外国人宿泊", to23, ctrl[k] + ["log_fguest"])):
            rows.append(ca._row(name, k, "最小二乗", ols(t, y, "fshare", c)))
            rows.append(ca._row(name, k, "操作変数", tsls(t, y, "fshare", "pred_share", c)))
        # リード: 2年後の割合を、今年の割合と並べて入れる。今年の犯罪を2年後の割合が説明するなら、県ごとの別の流れが疑わしい
        t = d.dropna(subset=["fshare_lead2"])
        rows.append(ca._row("リード(2年後の割合の係数)", k, "最小二乗", ols(t, y, "fshare_lead2", ctrl[k] + ["fshare"])))
        rows.append(ca._row("リード(同じ式の今年の割合)", k, "最小二乗", ols(t, y, "fshare", ctrl[k] + ["fshare_lead2"])))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = pd.read_csv(ca.OUT / "crime_panel.csv")
    r = run(d)
    r.to_csv(ca.OUT / "crime_checks.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.round(3).to_string(index=False))
