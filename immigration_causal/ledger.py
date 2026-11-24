"""外国人住民1人あたり・1年あたりの便益と費用(2024年前後)の概算。

費用の項目は参政党の公約(2025年参院選・2026年衆院選)が挙げるものに沿う。
各数値の出典は SOURCES に、計算の仮定は関数の中に書く。幅のある項目は (低, 中, 高) で持つ。
税・社会保険料の支払いと、将来の年金などの給付は、両方そろわないので表に入れない(財政は別に扱う)。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

import economy

ROOT = Path(__file__).resolve().parent

FOREIGN_RESIDENTS = 3_768_977          # 在留外国人 2024年末(在留外国人統計 明細表の総数)
FOREIGN_WORKERS = 2_302_587            # 外国人雇用状況 2024年10月末(厚労省)
FOREIGN_MONTHLY_WAGE = 254_300         # 賃金構造基本統計調査 外国人労働者計の賃金(千円→円、厚労省 09.pdf)
THEFT_LOSS_PER_CASE = 157_396          # 窃盗 1件あたりの被害額 2024年(警察庁「令和6年の犯罪」表52)
CRIMES_PER_FOREIGNER = (0.0, 0.085, 0.11)  # 外国人1人増で年に増える刑法犯(本分析: 計画の式で0、初期の犯罪率を統制して0.07〜0.11)
UNREPORTED_FACTOR = (1.0, 1.0, 2.0)    # 届け出られない分・被害者の精神的損害などの上乗せ(日本の推計なし、高は2倍と仮定)
FOREIGN_INMATES = 2_227                # 外国人受刑者 2024年末(法務省 矯正統計)
CORRECTIONS_SPENT = 246_678e6          # 矯正官署 支出済歳出額 2024年度(法務省 決算の概要)
CUSTODY_DAILY = 40_451                 # 刑事施設 1日平均収容人員 2024年(法務省 矯正統計)
DETENTION_DIRECT = (6e8, 7.5e8, 9e8)   # 入管の被収容者の食糧費3〜5億+医療2億超+送還1〜2億(入管庁 2021年資料)
ISA_SPENT = 87_073e6                   # 出入国在留管理庁 支出済歳出額 2024年度(上限: 入国審査なども含む)
WELFARE_FOREIGN_HH = 47_332            # 世帯主が外国籍の生活保護世帯 2024年度月平均(厚労省)
WELFARE_TOTAL_HH = 1_650_674           # 生活保護世帯の総数 2024年度月平均(同)
WELFARE_TOTAL_COST = 3.7e12            # 生活保護費負担金 事業費ベース 約3.7兆円(厚労省、2026年度当初予算の値で代用)
STUDENT_SCHOLARSHIP = 224e8            # 外国人留学生奨学金制度 2024年度予算(文科省)
JAPANESE_EDU = (6.15e8, 10e8, 20e8)    # 地域日本語教育推進事業 6.15億(2026年度)を下限、国の日本語教育全体で20億程度を上限と仮定
KOKUHO_FOREIGN_MED = 1_240e8           # 国保の外国人の総医療費(厚労省 国保課)
KOKUHO_FOREIGN_N = 970_000
KOKUHO_TOTAL_MED = 89_268e8
KOKUHO_FOREIGN_SHARE = 0.040
WAGE_ELASTICITY = (-0.1, -0.3, -1.0)   # Borjas (1995): 労働者1%増で賃金が何%変わるか、中心-0.3


def per_resident(x: float) -> float:
    return x / FOREIGN_RESIDENTS


def national_accounts() -> dict:
    """2023年度の名目県内総生産・県民所得・雇用者報酬・就業者数の全国計(県民経済計算)。"""
    out = {}
    for name, f in {"gdp": "soukatu1", "ni": "soukatu5", "comp": "soukatu6", "workers": "soukatu10"}.items():
        d = economy.read_soukatu(economy.RAW / f"{f}.xlsx")
        out[name] = d[d["year"] == 2023]["v"].sum()
    # 金額の表の単位は百万円
    for k in ("gdp", "ni", "comp"):
        out[k] *= 1e6
    return out


def benefits() -> list[dict]:
    na = national_accounts()
    labor_share_gdp = na["comp"] / na["gdp"]
    s = na["comp"] / na["ni"]
    m = FOREIGN_WORKERS / na["workers"]
    wage_bill = FOREIGN_WORKERS * FOREIGN_MONTHLY_WAGE * 12
    value_added = wage_bill / labor_share_gdp
    surplus = [0.5 * s * abs(e) * m ** 2 * na["ni"] for e in WAGE_ELASTICITY]
    return [
        {"項目": "GDPへの寄与(総額)", "区分": "便益", "低": per_resident(value_added), "中": per_resident(value_added),
         "高": per_resident(value_added),
         "注": f"外国人労働者{FOREIGN_WORKERS:,}人×月給×12÷労働分配率{labor_share_gdp:.2f}。賞与・残業を含まない"},
        {"項目": "  うち外国人本人の賃金", "区分": "便益(内訳)", "低": per_resident(wage_bill), "中": per_resident(wage_bill),
         "高": per_resident(wage_bill), "注": "大部分は本人の所得になる"},
        {"項目": "日本人の取り分(移民余剰)", "区分": "便益", "低": per_resident(surplus[0]), "中": per_resident(surplus[1]),
         "高": per_resident(surplus[2]),
         "注": f"Borjas: ½×s×|e|×m²×国民所得、s={s:.2f}、m={m:.3f}、e=-0.1/-0.3/-1"},
    ]


def costs() -> list[dict]:
    crime = [c * THEFT_LOSS_PER_CASE * u for c, u in zip(CRIMES_PER_FOREIGNER, UNREPORTED_FACTOR)]
    prison = FOREIGN_INMATES * CORRECTIONS_SPENT / CUSTODY_DAILY
    welfare = WELFARE_FOREIGN_HH * WELFARE_TOTAL_COST / WELFARE_TOTAL_HH
    return [
        {"項目": "犯罪の被害(窃盗の被害額で評価)", "区分": "費用", "低": crime[0], "中": crime[1], "高": crime[2],
         "注": "1人あたり増える件数×窃盗1件の被害額。高は届け出られない分などで2倍"},
        {"項目": "刑務所(外国人受刑者)", "区分": "費用", "低": per_resident(prison), "中": per_resident(prison),
         "高": per_resident(prison), "注": f"受刑者{FOREIGN_INMATES:,}人×(矯正の支出÷1日平均収容人員)"},
        {"項目": "入管の収容・送還", "区分": "費用", "低": per_resident(DETENTION_DIRECT[0]),
         "中": per_resident(DETENTION_DIRECT[1]), "高": per_resident(ISA_SPENT),
         "注": "低・中は食糧費・医療費・送還費のみ、高は入管庁の支出全体(入国審査も含む過大な上限)"},
        {"項目": "生活保護", "区分": "費用", "低": per_resident(welfare), "中": per_resident(welfare),
         "高": per_resident(welfare),
         "注": "世帯主が外国籍の世帯×1世帯あたりの平均保護費。特別永住者の高齢世帯を含む"},
        {"項目": "留学生の奨学金", "区分": "費用", "低": per_resident(STUDENT_SCHOLARSHIP),
         "中": per_resident(STUDENT_SCHOLARSHIP), "高": per_resident(STUDENT_SCHOLARSHIP), "注": "国費留学生など"},
        {"項目": "日本語教育(国)", "区分": "費用", "低": per_resident(JAPANESE_EDU[0]), "中": per_resident(JAPANESE_EDU[1]),
         "高": per_resident(JAPANESE_EDU[2]), "注": "自治体の負担は含まない"},
    ]


def kokuho() -> dict:
    per_foreign = KOKUHO_FOREIGN_MED / KOKUHO_FOREIGN_N
    per_all = KOKUHO_TOTAL_MED / (KOKUHO_FOREIGN_N / KOKUHO_FOREIGN_SHARE)
    return {"外国人1人あたり医療費": per_foreign, "国保全体1人あたり医療費": per_all, "比": per_foreign / per_all}


def main() -> pd.DataFrame:
    rows = benefits() + costs()
    d = pd.DataFrame(rows)
    cost = d[d["区分"] == "費用"][["低", "中", "高"]].sum()
    d.loc[len(d)] = {"項目": "費用の合計", "区分": "費用", **cost.to_dict(), "注": ""}
    return d


if __name__ == "__main__":
    d = main()
    d.to_csv(ROOT / "output" / "ledger.csv", index=False)
    pd.set_option("display.width", 220)
    show = d.copy()
    for c in ("低", "中", "高"):
        show[c] = (show[c] / 1e4).round(2)
    print("単位: 万円/外国人住民1人/年")
    print(show[["項目", "低", "中", "高"]].to_string(index=False))
    print(kokuho())
    print(national_accounts())
