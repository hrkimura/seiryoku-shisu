"""テーマ1「減税と国民負担率35%」の計算。

金額は兆円、比率は断りがなければ割合(0〜1)。出典は SOURCES に対応する raw/ の資料。
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

HERE = Path(__file__).parent
RAW = HERE / "raw"

# 家計調査2025年平均 図Ⅰ-2-8(二人以上の世帯のうち勤労者世帯、月額の円)
HOUSEHOLD = {"income": 653_901, "earnings": 593_761, "deduction": 121_493, "consumption": 346_297}
# 2024年度国民経済計算: 家計勘定の賃金・俸給と、付表10・18
WAGES_2024 = 266.0929
EMPLOYER_SSC_2024 = 47.7925
CORP_NET_FINANCIAL, GOV_NET_FINANCIAL = 23.9276, -5.7574
CORP_NET_REAL, GOV_NET_REAL = 13.8562, -8.9119
# 付表10(2024年度、労使合計): 協会けんぽ・厚生年金・共済組合・組合健保
LABOUR_SSC_2024 = {"協会けんぽ": 10.5595, "厚生年金": 36.3449, "共済組合": 8.5884, "組合健保": 9.2762}
# 2026年度予算: 財務省 qanda022、総務省 参考計数資料 表1
VAT_NATIONAL, VAT_LOCAL = 26.7, 7.3556
# 人口推計 2026年7月1日確定値(万人): 15歳未満、15〜19歳
POP_UNDER15, POP_15_19 = 1311.1, 552.6
# 参政党の提言書: GDPの押し上げの上限、医療費の削減見込み(2025年参院選の公約)
PARTY_GDP_BOOST = 0.05
PARTY_MEDICAL_SAVING = 5.0
PARTY_RULE = -0.05
TARGET_RATE = 0.35


def parse_burden_table(text: str) -> dict[int, dict[str, float]]:
    """財務省「国民負担率の推移」を {年度: {rate(%), ni, gdp}} にする。"""
    out = {}
    for line in text.splitlines():
        m = re.search(r"\b((?:19|20)\d\d)\s+((?:[\d.]+\s+){10}[\d.]+)\s*$", line)
        if m:
            v = [float(x) for x in m.group(2).split()]
            out[int(m.group(1))] = {"rate": v[5], "ni": v[8], "gdp": v[10]}
    return out


def parse_row(text: str, scenario: str, label: str) -> dict[int, float]:
    """内閣府試算の付表から、指定した経済シナリオの行を {年度: 値} にする。"""
    start = re.search(rf"^\s+{scenario}\s", text, re.M).start()
    block = text[start:]
    row = next(l for l in block.splitlines() if l.startswith(label))
    nums = re.findall(r"▲?\s?\d+\.\d+", row[len(label):])
    vals = [float(n.replace("▲", "-").replace(" ", "")) for n in nums]
    return dict(zip(range(2024, 2041), vals, strict=True))


def take_home(h: dict[str, float], employer_rate: float, vat_share: float = 10 / 110) -> dict[str, float]:
    """手取りの割合。wide は事業主負担と消費税も働く人の負担とみなす、党に有利な数え方。"""
    employer = h["earnings"] * employer_rate
    vat = h["consumption"] * vat_share
    gross = h["income"] + employer
    return {
        "narrow": 1 - h["deduction"] / h["income"],
        "wide": 1 - (h["deduction"] + employer + vat) / gross,
    }


def years_to(target: float, start: float, growth: float) -> float:
    return math.log(target / start) / math.log(1 + growth)


def party_growth(net_demand: float, gap: float, yen_dummy: int) -> float:
    """提言書の図4の式(%)。net_demand は対GDP比の%。"""
    return 3.28 - 0.20 * net_demand + 0.45 * gap - 2.51 * yen_dummy


def debt_path(start: float, growth: float, extra: float, rates: dict[int, float],
              pb: dict[int, float], last: int = 2040) -> dict[int, float]:
    """債務残高の対GDP比。pb は今の制度のままの基礎的財政収支、extra は追加の赤字(いずれも対GDP比)。"""
    path = {2026: start}
    for y in range(2027, last + 1):
        path[y] = path[y - 1] * (1 + rates[y]) / (1 + growth) - pb[y] + extra
    return path


def debt_path_fixed_deficit(start: float, growth: float, deficit: float, last: int = 2040) -> dict[int, float]:
    """利払いも含む財政赤字を、対GDP比で一定に保つ場合。"""
    path = {2026: start}
    for y in range(2027, last + 1):
        path[y] = path[y - 1] / (1 + growth) + deficit
    return path


def compute() -> dict:
    burden = parse_burden_table((RAW / "sy202603a.txt").read_text())
    cao = (RAW / "cao2607.txt").read_text()
    b26, gdp24 = burden[2026], burden[2024]["gdp"]
    gdp, ni = b26["gdp"], b26["ni"]

    need = (b26["rate"] / 100 - TARGET_RATE) * ni
    vat = VAT_NATIONAL + VAT_LOCAL
    ssc_half = sum(LABOUR_SSC_2024.values()) / 2
    children = POP_UNDER15 + POP_15_19 / 5
    child = children * 1e4 * 12 * 1e5 / 1e12
    package = vat + ssc_half + child
    feedback = PARTY_GDP_BOOST * gdp * b26["rate"] / 100 * ni / gdp
    net_pkg = package - feedback

    now_fin = (CORP_NET_FINANCIAL + GOV_NET_FINANCIAL) / gdp24
    now_real = (CORP_NET_REAL + GOV_NET_REAL) / gdp24
    room = {k: (v - PARTY_RULE) * gdp for k, v in (("financial", now_fin), ("real", now_real))}

    sc = "成長戦略実現ケース②"
    start = re.search(r"^\s+成長戦略実現ケース②[^\n]*兆円程度", cao, re.M).start()
    pct = lambda label: {y: v / 100 for y, v in parse_row(cao[start:], sc, label).items()}
    rates, pb = pct("実効金利"), pct("国・地方の基礎的財政収支（対名目GDP比）")
    d0 = pct("国・地方の公債等残高（対名目GDP比）")[2026]
    # 党のルールは社会保障基金を含む一般政府の収支、債務は国・地方の値なので、2024年度の両者の差で範囲をそろえる
    central_local = pct("国・地方の財政収支（対名目GDP比）")[2024]
    rule_deficit = CORP_NET_FINANCIAL / gdp24 - PARTY_RULE + GOV_NET_FINANCIAL / gdp24 - central_local
    debt = {
        "baseline_3": debt_path(d0, 0.03, 0.0, rates, pb),
        "package_5": debt_path(d0, 0.05, net_pkg / gdp, rates, pb),
        "package_3": debt_path(d0, 0.03, net_pkg / gdp, rates, pb),
        "rule_5": debt_path_fixed_deficit(d0, 0.05, rule_deficit),
        "rule_3": debt_path_fixed_deficit(d0, 0.03, rule_deficit),
    }
    growth = {y: burden[y]["gdp"] / burden[y - 1]["gdp"] - 1 for y in burden if y - 1 in burden}
    now_pct = now_fin * 100
    return {
        "burden": burden, "need": need, "vat": vat, "vat_pt": vat / ni * 100,
        "ssc_half": ssc_half, "ssc_pt": ssc_half / ni * 100,
        "rate_after": b26["rate"] - (vat + ssc_half) / ni * 100,
        "children": children, "child": child, "package": package, "package_gdp": package / gdp * 100,
        "feedback": feedback, "net_package": net_pkg,
        "net_demand_now": {"financial": now_pct, "real": now_real * 100}, "room": room,
        "net_demand_after": (now_fin - net_pkg / gdp) * 100,
        "medical_pt": PARTY_MEDICAL_SAVING / ni * 100,
        "take_home": take_home(HOUSEHOLD, EMPLOYER_SSC_2024 / WAGES_2024),
        "years_1000": {g: years_to(1000, gdp, g / 100) for g in (3, 5)},
        "party_growth": {
            "now": party_growth(now_pct, 2, 0), "rule": party_growth(-5, 2, 0),
            "rule_dummy": party_growth(-5, 2, 1), "rule_no_gap": party_growth(-5, 0, 0),
        },
        "years_5pct": [y for y, g in growth.items() if g >= 0.05],
        "avg_growth_2022_2025": ((burden[2025]["gdp"] / burden[2021]["gdp"]) ** 0.25 - 1) * 100,
        "rule_deficit": rule_deficit * 100, "debt": debt,
    }


if __name__ == "__main__":
    r = compute()
    (HERE / "results.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in r.items() if k not in ("burden", "debt")}, ensure_ascii=False, indent=1))
    for k, v in r["debt"].items():
        print(k, {y: round(x * 100) for y, x in v.items() if y in (2026, 2030, 2035, 2040)})
