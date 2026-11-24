"""外国人住民1人あたり・1年あたりの財政の出入り(その年の現金の流れ、粗い試算)。

払う側: 外国人労働者の賃金に税・社会保険料の率を掛け、外国人住民の人数で割る。働いていない外国人の負担
(国保保険料・消費税など)は入れないので、払う側は少なめに出る。
受け取る側: 日本全体の年齢別の1人あたり給付(医療・教育・年金・福祉)を、在留外国人の年齢構成に当てはめる。
年金の保険料は将来の給付の約束と対になるので、含める場合と含めない場合を分けて示す。
数値の出典は REPORT.md と papers/costs/ に置いた資料。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import ledger
from age_standardize import foreign_age_sex

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"

ANNUAL_WAGE = ledger.FOREIGN_MONTHLY_WAGE * 12       # 所定内給与×12(賞与・残業を含まない)
SS_RATES = {"厚生年金": 0.183, "健康保険": 0.100, "雇用保険・労災等": 0.022}  # 労使合計(協会けんぽ平均10.00%)
INCOME_RESIDENT_TAX = 0.059     # 年収305万円・単身で所得税と住民税の合計を手計算した率(下の関数)
CONSUMPTION_SHARE = 0.6         # 手取りのうち日本国内で消費する割合(送金を考えて仮定)
CONSUMPTION_TAX = 10 / 110 * 0.95  # 軽減税率を考えた実効の率(仮定)
# 国民医療費 2024年度 年齢階級別 人口1人当たり(千円)、公費と保険料で賄う割合(患者負担11.8%を除く)
MED_PER_CAPITA = {(0, 14): 191.8, (15, 44): 152.6, (45, 64): 313.3, (65, 200): 809.8}
MED_PUBLIC_SHARE = 1 - 0.118
SCHOOL_SPENDING = 14.8149e12     # 地方教育費調査 学校教育費 2024会計年度(公立、幼稚園〜高校)
PENSION_TOTAL = 63.7e12          # 社会保障給付費 年金 2026年度予算ベース(厚労省)
WELFARE_OTHER_TOTAL = 35.8e12    # 同 福祉その他(介護・子育て・生活保護など)
WELFARE_TOTAL = 3.7e12           # 生活保護費(福祉その他から除き、ledger の生活保護と二重に数えない)
JAPAN_POP = 123.8e6
PENSION_ELIGIBILITY = (0.3, 0.6, 1.0)  # 外国人高齢者が日本人並みに年金を受け取る程度(加入期間が短いと少ない、仮定)
SCHOOL_ATTENDANCE = (0.5, 0.8, 1.0)    # 学齢の外国人の子が公立学校に通う割合(仮定)


def income_resident_tax_rate(wage: float = 305e4) -> float:
    """単身・扶養なしの給与所得者の所得税(復興税込み)と住民税の合計÷年収。"""
    kyuyo_kojo = max(55e4, min(195e4, wage * 0.3 + 8e4)) if wage > 180e4 else max(55e4, wage * 0.4 - 10e4)
    ss = wage * (0.183 + 0.100 + 0.006) / 2
    base_income = wage - kyuyo_kojo - ss
    income_tax = max(0, base_income - 48e4) * 0.05 * 1.021
    resident = max(0, base_income - 43e4) * 0.10 + 5e3
    return (income_tax + resident) / wage


def japan_age_pop() -> pd.Series:
    """2024年10月の総人口(5歳階級)。"""
    d = pd.read_excel(RAW / "pop" / "p2024.xlsx", header=None)
    hdr = d.iloc[6].tolist()
    r = d[(d[9] == "総人口") & (d[10] == "00000") & (d[12] == "男女計")].iloc[0]
    out = {}
    for j, h in enumerate(hdr):
        h = str(h)
        if "歳" in h and "～" in h:
            lo = int(h.split("～")[0])
            out[lo] = float(r[j]) * 1000
        elif "歳以上" in h:
            out[int(h.replace("歳以上", ""))] = float(r[j]) * 1000
    return pd.Series(out).sort_index()


def per_resident_revenue(include_pension: bool) -> float:
    ss = sum(v for k, v in SS_RATES.items() if include_pension or k != "厚生年金")
    take_home = ANNUAL_WAGE * (1 - income_resident_tax_rate(ANNUAL_WAGE) - sum(SS_RATES.values()) / 2)
    per_worker = ANNUAL_WAGE * (ss + income_resident_tax_rate(ANNUAL_WAGE)) + take_home * CONSUMPTION_SHARE * CONSUMPTION_TAX
    return per_worker * ledger.FOREIGN_WORKERS / ledger.FOREIGN_RESIDENTS


def per_resident_spending() -> dict[str, tuple[float, float, float]]:
    fa = foreign_age_sex().groupby("age")["n"].sum()
    n = fa.sum()
    med = sum(fa[(fa.index >= lo) & (fa.index <= hi)].sum() * v * 1e3 for (lo, hi), v in MED_PER_CAPITA.items())
    med = med * MED_PUBLIC_SHARE / n
    jp = japan_age_pop()
    school_age_jp = jp[5] * 4 / 5 + jp[10] + jp[15] * 3 / 5        # 6〜17歳を5歳階級から按分
    per_child = SCHOOL_SPENDING / school_age_jp
    kids = fa[(fa.index >= 6) & (fa.index <= 17)].sum() / n
    elderly_jp = jp[[a for a in jp.index if a >= 65]].sum()
    per_elderly = PENSION_TOTAL / elderly_jp
    old = fa[fa.index >= 65].sum() / n
    welfare_other = (WELFARE_OTHER_TOTAL - WELFARE_TOTAL) / JAPAN_POP
    return {
        # 低は国保の外国人加入者の実績(1人12.8万円)、中・高は日本全体の年齢別の値を当てはめたもの
        "医療(公費+保険)": (ledger.kokuho()["外国人1人あたり医療費"] * MED_PUBLIC_SHARE, med, med),
        "公立学校": tuple(kids * per_child * a for a in SCHOOL_ATTENDANCE),
        "年金": tuple(old * per_elderly * e for e in PENSION_ELIGIBILITY),
        # 福祉その他は介護など高齢者に偏るので、低は人口割りの半分、高は人口割り
        "福祉その他(生活保護を除く)": (welfare_other * 0.5, welfare_other * 0.75, welfare_other),
    }


OTHER_COSTS = ["生活保護", "留学生の奨学金", "刑務所(外国人受刑者)", "入管の収容・送還", "日本語教育(国)"]


def balance() -> pd.DataFrame:
    """財政の収支。払う側の低は支出の高と組み合わせる(最も不利な組み合わせ)。"""
    d = main()
    led = ledger.main().set_index("項目")
    spend = d.iloc[2:][["低", "中", "高"]].sum() + led.loc[OTHER_COSTS, ["低", "中", "高"]].sum()
    rows = []
    for name, rev in (("年金保険料を除く", d.iloc[0]), ("年金保険料を含む", d.iloc[1])):
        rows.append({"収支": name, "不利": rev["中"] - spend["高"], "中": rev["中"] - spend["中"],
                     "有利": rev["中"] - spend["低"]})
    return pd.DataFrame(rows)


def main() -> pd.DataFrame:
    rows = [{"項目": "税・社会保険料(年金保険料を除く)", "低": per_resident_revenue(False), "中": per_resident_revenue(False),
             "高": per_resident_revenue(False)},
            {"項目": "税・社会保険料(年金保険料を含む)", "低": per_resident_revenue(True), "中": per_resident_revenue(True),
             "高": per_resident_revenue(True)}]
    for k, (lo, mid, hi) in per_resident_spending().items():
        rows.append({"項目": k, "低": lo, "中": mid, "高": hi})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = main()
    d.to_csv(ROOT / "output" / "fiscal.csv", index=False)
    show = d.copy()
    for c in ("低", "中", "高"):
        show[c] = (show[c] / 1e4).round(1)
    print("単位: 万円/外国人住民1人/年")
    print(show.to_string(index=False))
    print("所得税+住民税の率:", round(income_resident_tax_rate(ANNUAL_WAGE), 3))
    b = balance()
    b.to_csv(ROOT / "output" / "fiscal_balance.csv", index=False)
    print((b.set_index("収支") / 1e4).round(1))
