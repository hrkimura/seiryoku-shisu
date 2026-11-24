"""年齢・所得・雇用が窃盗の結果を説明してしまわないかの確認(ユーザーの指摘を受けて2026-11-23に追加)。

統制するのは日本人の若い男性の割合(15～34歳)。外国人自身の若さは「外国人が増えると犯罪が増える」経路の
一部なので統制しない(統制すると効果を消しすぎる)。所得は1人あたり県民所得、雇用は有効求人倍率。
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import crime_analysis as ca
import economy
import panel
from estimate import ols, tsls

RAW = Path(__file__).resolve().parent / "data" / "raw" / "pop"
DB_FILES = ["a2020.xlsx", "a2021.xlsx", "a2022.xlsx", "a2023.xlsx", "p2024.xlsx"]
YOUNG = ["15～19歳", "20～24歳", "25～29歳", "30～34歳"]


def _db(path: Path) -> pd.DataFrame:
    d = pd.read_excel(path, header=None, dtype=str)
    h = next(i for i in range(12) if "時間軸コード" in d.iloc[i].tolist())
    cols = d.iloc[h].tolist()
    b = d.iloc[h + 1:].copy()
    b.columns = cols
    b = b[(b["人口区分"] == "日本人人口") & (b["性別"] == "男")]
    b = b[b["都道府県コード"].str.fullmatch(r"\d{2}000") & (b["都道府県コード"] != "00000")]
    return pd.DataFrame({"pref": b["都道府県コード"].str[:2].astype(int),
                         "year": b["時点"].str[:4].astype(int),
                         "jm_young": b[YOUNG].astype(float).sum(axis=1) * 1000})


def _blocks(path: Path, year: int) -> pd.DataFrame:
    """第2表の形(総人口 計・男・女、日本人人口 計・男・女の順に47行ずつ)から日本人の男を取る。"""
    d = pd.read_excel(path, header=None)
    rows = []
    for i in range(len(d)):
        v = d.iloc[i].tolist()
        names = [x for x in v if isinstance(x, str) and panel.pref_code(re.sub(r"\s", "", x)) is not None
                 and re.sub(r"\s", "", x).endswith(("都", "道", "府", "県"))]
        if not names:
            continue
        k = v.index(names[0])
        nums = [float(x) for x in v[k + 1:] if isinstance(x, (int, float)) and not pd.isna(x)]
        rows.append((panel.pref_code(re.sub(r"\s", "", names[0])), nums))
    assert len(rows) == 47 * 6, (path, len(rows))
    male_jp = rows[47 * 4:47 * 5]
    # 数値の並びは 総数, 0～4, 5～9, 10～14, 15～19, 20～24, 25～29, 30～34, …
    return pd.DataFrame({"pref": [p for p, _ in male_jp], "year": year,
                         "jm_young": [sum(n[4:8]) * 1000 for _, n in male_jp]})


def japanese_young_men() -> pd.DataFrame:
    parts = [_blocks(RAW / "a2015.xlsx", 2015), _blocks(RAW / "p2025.xlsx", 2025)]
    parts += [_db(RAW / f) for f in DB_FILES]
    d = pd.concat(parts).drop_duplicates(["pref", "year"])
    assert d.groupby("year").size().eq(47).all()
    return d


def income_and_jobs() -> pd.DataFrame:
    inc = economy.read_soukatu(economy.RAW / "soukatu7.xlsx").rename(columns={"v": "inc_pc"})
    b = pd.read_csv(panel.RAW / "SSDSE-B-2026.csv", encoding="cp932", skiprows=[1])
    jobs = pd.DataFrame({"pref": b["Code"].str[1:3].astype(int), "year": b["SSDSE-B-2026"].astype(int),
                         "job_ratio": b["F3103"].astype(float) / b["F3102"].astype(float)})
    return inc.merge(jobs, on=["pref", "year"])


def run(d: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(japanese_young_men(), on=["pref", "year"], how="left").merge(income_and_jobs(), on=["pref", "year"], how="left")
    d["jm_young_share"] = 100 * d["jm_young"] / d["pop"]
    d["log_inc"] = np.log(d["inc_pc"])
    t = d[(d["year"] >= 2015) & (d["year"] <= 2023)].reset_index(drop=True)
    rows = []
    sets = {"初期の犯罪率×年のみ": [], "+日本人の若い男性の割合": ["jm_young_share"],
            "+1人あたり県民所得": ["log_inc"], "+有効求人倍率": ["job_ratio"],
            "+3つすべて": ["jm_young_share", "log_inc", "job_ratio"]}
    for k in ("total", "theft", "nontheft"):
        y0 = t[t["year"] == 2015].set_index("pref")[f"y_{k}"]
        init = []
        for yr in sorted(t["year"].unique())[1:]:
            c = f"init_{k}_{yr}"
            t[c] = t["pref"].map(y0) * (t["year"] == yr)
            init.append(c)
        for name, extra in sets.items():
            for m, fit in (("最小二乗", ols(t, f"y_{k}", "fshare", init + extra)),
                           ("操作変数", tsls(t, f"y_{k}", "fshare", "pred_share", init + extra))):
                rows.append({"outcome": k, "spec": name, "method": m, "coef": fit.coef, "lo": fit.ci[0],
                             "hi": fit.ci[1], "n": fit.n, "F": fit.first_stage_f})
    # 統制変数どうしの関係(外国人の割合の変化と、日本人の若い男性の割合の変化)
    print(t[["fshare", "jm_young_share", "log_inc", "job_ratio"]].corr().round(2))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = pd.read_csv(ca.OUT / "crime_panel.csv")
    r = run(d)
    r.to_csv(ca.OUT / "crime_confounders.csv", index=False)
    pd.set_option("display.width", 200)
    print(r.round(3).to_string(index=False))
