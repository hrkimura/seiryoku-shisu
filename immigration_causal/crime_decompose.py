"""外国人1人あたりに直した効果: 刑法犯全体の増加と、来日外国人による刑法犯の検挙件数の増加を比べる。

水準(人口10万人あたりの件数)で推定すると、割合1pt(人口10万人あたり外国人1,000人)あたりの件数になる。
1,000で割れば、外国人1人が増えたときの年間の件数。
"""
from __future__ import annotations

import pandas as pd

import crime
import crime_analysis as ca
from crime_robust import add_controls
from estimate import ols, tsls


def run(d: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(crime.foreign_arrests(), on=["pref", "year"], how="left")
    d["r_total"] = d["total"] / d["pop"] * 1e5
    d["r_theft"] = d["theft"] / d["pop"] * 1e5
    d["r_fcases"] = d["fcases"] / d["pop"] * 1e5
    rows = []
    for sample, t in (("2014-2025", d), ("2019-2025", d[d["year"] >= 2019])):
        t = t.copy()
        y0 = t[t["year"] == t["year"].min()].set_index("pref")["r_total"]
        cols = []
        for yr in sorted(t["year"].unique())[1:]:
            c = f"c0_{yr}"
            t[c] = t["pref"].map(y0) * (t["year"] == yr)
            cols.append(c)
        for y in ("r_total", "r_theft", "r_fcases"):
            if t[y].isna().any():
                continue
            for ctrl_name, ctrl in (("年の固定効果のみ", []), ("+初期の犯罪率×年", cols)):
                for m, fit in (("最小二乗", ols(t, y, "fshare", ctrl)),
                               ("操作変数", tsls(t, y, "fshare", "pred_share", ctrl))):
                    rows.append({"sample": sample, "outcome": y, "ctrl": ctrl_name, "method": m,
                                 "per_foreigner": fit.coef / 1000, "lo": fit.ci[0] / 1000,
                                 "hi": fit.ci[1] / 1000, "F": fit.first_stage_f, "n": fit.n})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = pd.read_csv(ca.OUT / "crime_panel.csv")
    r = run(d)
    r.to_csv(ca.OUT / "crime_per_foreigner.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.round(4).to_string(index=False))
