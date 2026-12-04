"""結果を見た後の探索: 外国人が増えた県で増えた来日外国人の検挙は、住んでいる外国人か、外から来た人か。

予想は計算の前に REPORT.md に書いた(「住んでいる外国人か、外から来た人か」の節)。
1. 外国人延べ宿泊者数(観光)の統制
2. 隣の県の外国人の割合
3. 全国の国籍別の検挙と在留者数の比較
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import crime
import crime_analysis as ca
import panel
from estimate import tsls
from heterogeneity import base_controls
from lag_check import iv_multi

SEIANKI = ca.ROOT / "data" / "raw" / "seianki" / "r07_3.xlsx"
YEAR_OF = {"H28": 2016, "H29": 2017, "H30": 2018, "R元": 2019, "R2": 2020, "R3": 2021, "R4": 2022, "R5": 2023,
           "R6": 2024, "R7": 2025}
# 警察庁の国籍の区分(中国は台湾・香港等を含む)と、在留外国人統計の区分の対応
RESIDENT_GROUPS = {"中国": ["中国", "台湾"], "韓国・朝鮮": ["韓国・朝鮮"], "ベトナム": ["ベトナム"], "フイリピン": ["フィリピン"],
                   "ブラジル": ["ブラジル"], "アメリカ": ["米国"], "タイ": ["タイ"], "ネパール": ["ネパール"],
                   "インドネシア": ["インドネシア"]}
ADJ_KM = 25.0


def parse_nationality(raw: pd.DataFrame) -> pd.DataFrame:
    """犯罪情勢 図表3-3-3 → 国籍×年の来日外国人の検挙件数・人員(長い形)。"""
    years = [YEAR_OF[str(v)] for v in raw.iloc[1, 4:14]]
    rows, block, nat = [], None, None
    for _, r in raw.iterrows():
        head = str(r[1])
        if head.startswith("外国人検挙件数"):
            block = "cases"
        elif head.startswith("外国人検挙人員"):
            block = "persons"
        if block is None:
            continue
        if isinstance(r[2], str) and r[2].strip():
            nat = r[2].strip()
        elif str(r[3]).strip() == "うち来日" and isinstance(r[2], float) and nat is not None and head == "nan":
            for y, v in zip(years, r[4:14]):
                rows.append({"国籍": nat, "year": y, block: int(v)})
            nat = None
        if head != "nan" and not head.startswith("外国人"):
            block = None
    d = pd.DataFrame(rows)
    return d.groupby(["国籍", "year"], as_index=False).first()


def national_residents() -> pd.DataFrame:
    """在留外国人統計(12月末)の全国の人数を、警察庁の国籍の区分にまとめる。"""
    f = panel.foreign_panel().groupby("year")[panel.ALL].sum()
    return pd.DataFrame({nat: f[cols].sum(axis=1) for nat, cols in RESIDENT_GROUPS.items()}).stack().rename(
        "residents").reset_index().rename(columns={"level_1": "国籍"})


def nationality_table(raw: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    d = parse_nationality(raw).merge(res, on=["国籍", "year"], how="inner")
    d["件数/千人"] = 1000 * d["cases"] / d["residents"]
    d["人員/千人"] = 1000 * d["persons"] / d["residents"]
    d["件数/人員"] = d["cases"] / d["persons"]
    return d


def pref_adjacency(units: pd.DataFrame, km: float = ADJ_KM) -> pd.DataFrame:
    """役場どうしが km 以内にある県の組を、隣り合う県とする。units は code・lon・lat。"""
    u = units.dropna(subset=["lon", "lat"]).reset_index(drop=True)
    pref = u["code"].str[:2].astype(int).to_numpy()
    lon, lat = np.radians(u["lon"].to_numpy()), np.radians(u["lat"].to_numpy())
    pairs = set()
    for i in range(len(u)):
        a = np.sin((lat - lat[i]) / 2) ** 2 + np.cos(lat[i]) * np.cos(lat) * np.sin((lon - lon[i]) / 2) ** 2
        dist = 2 * 6371 * np.arcsin(np.sqrt(a))
        for p in np.unique(pref[(dist < km) & (pref != pref[i])]):
            pairs.add((int(min(pref[i], p)), int(max(pref[i], p))))
    return pd.DataFrame(sorted(pairs), columns=["a", "b"])


def neighbor_share(d: pd.DataFrame, adj: pd.DataFrame) -> pd.DataFrame:
    """隣り合う県の外国人の割合と予想される割合(人口で重みづけ: 外国人の合計÷人口の合計)。"""
    both = pd.concat([adj, adj.rename(columns={"a": "b", "b": "a"})], ignore_index=True)
    x = d[["pref", "year", "pop", "fshare", "pred_share"]].copy()
    x["f"] = x["fshare"] * x["pop"]
    x["z"] = x["pred_share"] * x["pop"]
    m = both.merge(x.rename(columns={"pref": "b"}), on="b").groupby(["a", "year"])[["f", "z", "pop"]].sum()
    out = pd.DataFrame({"nb_fshare": m["f"] / m["pop"], "nb_pred": m["z"] / m["pop"]}).reset_index()
    return d.merge(out.rename(columns={"a": "pref"}), on=["pref", "year"], how="left")


def add_outcomes(d: pd.DataFrame, arrests: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(arrests, on=["pref", "year"], how="left")
    d["y_fc"] = d["fcases"] / d["pop"] * 1e5
    d["y_fp"] = d["fpersons"] / d["pop"] * 1e5
    d["y_lv"] = d["theft"] / d["pop"] * 1e5
    return d


def _row(name: str, k: str, b: float, se: float, n: int, **extra) -> dict:
    return {"確認": name, "結果": k, "係数": b, "下": b - 1.96 * se, "上": b + 1.96 * se, "n": n, **extra}


def tourism_check(d: pd.DataFrame, tour: pd.DataFrame) -> pd.DataFrame:
    """2019〜2023年(宿泊者数のある年)で、宿泊者数の統制の有無を比べる。"""
    t = d[d["year"].between(2019, 2023)].merge(tour, on=["pref", "year"]).reset_index(drop=True)
    rows = []
    for k in ("fc", "fp", "lv", "theft"):
        tt, c = base_controls(t, k, 2019)
        for label, cc in (("宿泊者数なし", c), ("+外国人延べ宿泊者数(log)", c + ["log_fguest"])):
            f = tsls(tt, f"y_{k}", "fshare", "pred_share", cc)
            rows.append(_row(f"1. 観光 2019〜2023 {label}", k, f.coef, f.se, f.n))
    return pd.DataFrame(rows)


def neighbor_check(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, a, b in (("theft", 2014, 2025), ("lv", 2014, 2025), ("fc", 2019, 2025), ("fp", 2019, 2025)):
        t = d[d["year"].between(a, b)].dropna(subset=[f"y_{k}", "nb_fshare"]).reset_index(drop=True)
        tt, c = base_controls(t, k, a)
        fit = iv_multi(tt, f"y_{k}", ["fshare", "nb_fshare"], ["pred_share", "nb_pred"], c)
        se = np.sqrt(np.diag(fit["v"]))
        rows.append(_row(f"2. 隣の県 {a}〜{b} 自分の県", k, fit["b"][0], se[0], fit["n"]))
        rows.append(_row(f"2. 隣の県 {a}〜{b} 隣の県", k, fit["b"][1], se[1], fit["n"]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import crime_checks
    import neighbor

    d = add_outcomes(pd.read_csv(ca.OUT / "crime_panel.csv"), crime.foreign_arrests())
    units = neighbor.all_units()
    adj = pref_adjacency(pd.concat([units[["code"]], neighbor.locate(units["code"])], axis=1))
    adj.to_csv(ca.OUT / "pref_adjacency.csv", index=False)
    d = neighbor_share(d, adj)
    r = pd.concat([tourism_check(d, crime_checks.tourism()), neighbor_check(d)], ignore_index=True)
    r.to_csv(ca.OUT / "resident_or_visitor.csv", index=False)
    nat = nationality_table(pd.read_excel(SEIANKI, sheet_name="3-3-3", header=None), national_residents())
    nat.to_csv(ca.OUT / "arrests_by_nationality.csv", index=False)
    pd.set_option("display.width", 250)
    print("隣り合う県の組:", len(adj))
    print(r.round(3).to_string(index=False))
    print(nat[nat["year"].isin([2016, 2019, 2022, 2025])].round(2).to_string(index=False))
