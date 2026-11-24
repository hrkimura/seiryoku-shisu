"""外国人住民の刑法犯の検挙人員を、日本全体の年齢別の検挙率で期待される人数と比べる(2024年)。

実際の値: 外国人の刑法犯検挙人員(来日外国人+その他の外国人)から短期滞在(観光客など住民でない人)を除いたもの。
期待値: 在留外国人(2023年末と2024年末の平均)の年齢構成 × 全国の年齢層別の検挙率(人口10万人あたり、男女計)。
性別は全刑法犯の年齢×性別の表がないので、検挙人員に占める女性の割合を仮定した感度分析で幅を示す。
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
BINS = [(14, 19), (20, 24), (25, 29), (30, 34), (35, 39), (40, 44), (45, 49), (50, 54), (55, 59), (60, 64),
        (65, 69), (70, 74), (75, 79), (80, 84), (85, 89), (90, 200)]
ACTUAL_2024 = {"来日外国人": 6368, "その他の外国人": 4096}  # 警察庁 R07_26 表129
SHORT_STAY_SHARE = 0.081178  # 白書 図表4-11(2025年)の短期滞在の割合を2024年にも当てはめる


def japan_counts_rates(year_col: str = "R6") -> tuple[pd.Series, pd.Series]:
    d = pd.read_excel(RAW / "arrests" / "r06_1.xlsx", sheet_name="1-1-6", header=None)
    j = d.iloc[1].tolist().index(year_col)
    rates, counts = {}, {}
    for i in range(3, len(d) - 1, 2):
        lab = str(d.iloc[i, 0])
        m = re.match(r"(\d+)-(\d+)歳|(\d+)歳以上", lab)
        if not m:
            continue
        lo = int(m.group(1) or m.group(3))
        rates[lo] = float(d.iloc[i + 1, j])
        counts[lo] = float(d.iloc[i, j])
    return pd.Series(counts).sort_index(), pd.Series(rates).sort_index()


def japan_rates(year_col: str = "R6") -> pd.Series:
    return japan_counts_rates(year_col)[1]


def overall_rate(year_col: str = "R6") -> float:
    """14歳以上の全体の率(人口10万人あたり)。年齢別の人数と率から人口を逆算する。"""
    c, r = japan_counts_rates(year_col)
    return float(c.sum() / (c / r).sum())


def age_of(s: str) -> int:
    return int(re.match(r"(\d+)", str(s)).group(1))


def foreign_age_sex(years=("p2023", "p2024")) -> pd.DataFrame:
    frames = []
    for y in years:
        d = pd.read_csv(RAW / "zairyu" / f"{y}_detail.csv")
        d["age"] = d["年齢"].map(age_of)
        d["sex"] = d["性別"].str.extract(r"(男|女)")[0]
        frames.append(d.groupby(["age", "sex"])["人数"].sum())
    return (sum(frames) / len(frames)).rename("n").reset_index()


def bin_of(age: int) -> int | None:
    for lo, hi in BINS:
        if lo <= age <= hi:
            return lo
    return None


def expected(fa: pd.DataFrame, rates: pd.Series) -> float:
    fa = fa.assign(b=fa["age"].map(bin_of)).dropna(subset=["b"])
    # 外国人の年齢は80歳以上でまとめられているので、80歳以上は80～84歳の率を使う(人数は少ない)
    return float((fa["n"] * fa["b"].map(rates) / 1e5).sum())


def sex_adjusted(fa: pd.DataFrame, rates: pd.Series, female_share: float, jp_male_share: float = 0.49) -> float:
    """男女の検挙率の比を全年齢で一定と仮定し、外国人の各年齢の男女比で期待値を直す。"""
    fa = fa.assign(b=fa["age"].map(bin_of)).dropna(subset=["b"])
    # 日本の人口の男女比を jp_male_share とすると、男の率 = 率 × (1-f)/m、女の率 = 率 × f/(1-m)
    k = {"男": (1 - female_share) / jp_male_share, "女": female_share / (1 - jp_male_share)}
    return float((fa["n"] * fa["b"].map(rates) / 1e5 * fa["sex"].map(k)).sum())


def main() -> pd.DataFrame:
    rates = japan_rates()
    fa = foreign_age_sex()
    actual_all = sum(ACTUAL_2024.values())
    actual_res = actual_all * (1 - SHORT_STAY_SHARE)
    n14 = fa.loc[fa["age"] >= 14, "n"].sum()
    rows = [{"比較": "外国人住民(14歳以上)", "人数": round(n14)},
            {"比較": "実際の検挙人員(全外国人)", "人数": actual_all},
            {"比較": "実際の検挙人員(短期滞在を除く推計)", "人数": round(actual_res)},
            {"比較": "期待値: 全国の平均の率(年齢をそろえない)", "人数": round(n14 * overall_rate() / 1e5)},
            {"比較": "期待値: 年齢をそろえる", "人数": round(expected(fa, rates))}]
    for f in (0.20, 0.25):
        rows.append({"比較": f"期待値: 年齢+性別(女性の割合{f:.0%}と仮定)", "人数": round(sex_adjusted(fa, rates, f))})
    out = pd.DataFrame(rows)
    out["実際÷期待"] = (actual_res / out["人数"]).round(2)
    out.loc[:2, "実際÷期待"] = None
    male = fa[fa["age"].between(20, 34)].groupby("sex")["n"].sum()
    print("20～34歳の外国人の男の割合:", round(male["男"] / male.sum(), 3))
    return out


if __name__ == "__main__":
    r = main()
    r.to_csv(ROOT / "output" / "age_standardized.csv", index=False)
    print(r.to_string(index=False))
