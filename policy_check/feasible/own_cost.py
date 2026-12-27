"""公約に数量(率・単価・人数)が書かれた約束の、統計からの試算(年、兆円)。決まりは RULES.md の「費用の出どころをそろえる」。"""
from __future__ import annotations

EMPLOYER = 0.183 / 2 + 0.099 / 2  # 給与に上乗せされる事業主の厚生年金と健康保険(協会けんぽの全国平均、2026年度)
CARE_WORKERS = 2_126_227  # 介護職員、2024年10月。mhlw.go.jp/stf/newpage_67507.html
# 保育所等の保育士と補助者、地域型保育の従事者(常勤換算、2025年10月。社会福祉施設等調査)、幼保連携型認定こども園の本務教員(2025年5月。学校基本調査)
CHILDCARE_WORKERS = 379_520 + 32_607 + 39_355 + 157_287
ADJUSTMENT_GRANT = 0.6771  # 介護給付費の5%に当たる国の調整交付金、2026年度予算案。mhlw.go.jp/content/12300000/001668461.pdf
SUPPORT_FOR_ELDERLY = 7.5  # 後期高齢者支援金、2025年度予算ベース。mhlw.go.jp/content/12401000/001584438.pdf
NURSERY_FEES = 0.44  # 0〜2歳の無償化の政府試算(日本経済新聞 2017年9月27日)。所得を問わない全国の保育料の総額は統計が見つからない
CLASS_OF_30 = 0.17 * 3  # 小中学校の30人学級。国庫負担は約1,700億円で、国の負担は3分の1(文科省の2021年の国会答弁、しんぶん赤旗 2021年3月18日)
PUPILS = 5_812_375  # 小学生、2025年度。学校基本調査
UNDER_300, UNDER_600 = 0.10, 0.355  # 児童のいる世帯のうち年収300万円以下、600万円以下。前者は公約の引く値、後者は国民生活基礎調査


def raise_wages(workers: int, monthly: float) -> float:
    """月給を monthly 円上げる費用。"""
    return workers * monthly * 12 * (1 + EMPLOYER) / 1e12


def care_share(points: float) -> float:
    """介護給付費に占める国の負担を points ポイント上げる費用。"""
    return ADJUSTMENT_GRANT / 5 * points


def voucher(low: float, middle: float) -> float:
    """年収300万円以下の小学生に low 円、300万〜600万円に middle 円。"""
    return PUPILS * (UNDER_300 * low + (UNDER_600 - UNDER_300) * middle) / 1e12


def jcp_table(vat5: float) -> float:
    """共産の表の合計30兆円のうち、消費税5%(16.3兆円)と介護の国庫負担(1.3兆円)を試算に入れ替える。"""
    return 30 - 16.3 - 1.3 + vat5 + care_share(10)


def money(vat5: float) -> dict[str, float]:
    return {
        "介護と保育の月給を10万円増": raise_wages(CARE_WORKERS + CHILDCARE_WORKERS, 100_000),
        "介護の国の負担を25%から50%に": care_share(25), "後期高齢者支援金": SUPPORT_FOR_ELDERLY,
        "0〜2歳の保育": NURSERY_FEES, "30人学級": CLASS_OF_30, "体験バウチャー": voucher(65_000, 44_000), "共産の表": jcp_table(vat5),
    }
