"""約束に必要な速さと費用を、公的統計から計算して result.json に書く。"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
GHG_BASE = 1394          # 2013年度の排出量(百万トン)。削減目標は、この値に対する排出・吸収量で測る
WAGE_BEST = 7.0          # 1980年度(日額)。時間額では6.9%
RICE_REBOUND = 1994      # 冷夏で37%に落ちた翌年の反動(+9ポイント)。実力の伸びではないので除く


def yearly(now: float, goal: float, years: int) -> float:
    """毎年同じ幅で進むときの、1年あたりの幅。"""
    return (goal - now) / years


def growth(now: float, goal: float, years: int) -> float:
    """毎年同じ率で伸びるときの、1年あたりの率(%)。"""
    return 100 * ((goal / now) ** (1 / years) - 1)


def years_at(now: float, goal: float, rate: float) -> float:
    """毎年 rate% で伸びるとき、goal に届くまでの年数。"""
    return math.log(goal / now) / math.log(1 + rate / 100)


def best_step(series: dict[int, float], skip: int | None = None) -> float:
    return max(series[y] - series[y - 1] for y in series if y - 1 in series and y != skip)


def verdict(need: float, average: float, best: float) -> str:
    return "今の速さで届く" if need <= average else "過去最高なら届く" if need <= best else "前例がない"


def vat_loss(national: float, food_per_point: float, standard_to: float, food_to: float) -> float:
    """国の消費税収(兆円)から、税率を変えたときの国と地方の減収。10%のうち国の分は7.8%。"""
    total = national / 0.78
    standard = (total - 8 * food_per_point) / 10
    return (10 - standard_to) * standard + (8 - food_to) * food_per_point


def load(path: Path) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["name"], {})[int(r["year"])] = float(r["value"])
    return out


def main() -> None:
    s = load(HERE / "series.csv")
    wage, re_, food = s["最低賃金"], s["再エネ"], s["食料自給率"]
    cut = {y: 100 * (1 - v / GHG_BASE) for y, v in s["温室効果ガス"].items()}
    wage_avg = growth(wage[2016], wage[2026], 10)
    re_avg, cut_avg, food_avg = yearly(re_[2014], re_[2024], 10), yearly(cut[2014], cut[2024], 10), yearly(food[2015], food[2025], 10)
    long_food = [73, 68, 66, 65, 62, 60, 58, 57, 55, 55, 54, 53, 53, 54, 54, 53, 52, 53, 52, 53, 53, 51, 50, 50, 49, 48, 46, 46, 37,
                 46, 43, 42, 41, 40, 40, 40, 40, 40, 40, 40, 40, 39, 40, 41, 40, 39, 39, 39, 39, 39, 39, 38, 38, 37, 38, 37, 38, 38,
                 38, 38, 37]
    food_long = dict(enumerate(long_food, 1965))
    assert {y: food_long[y] for y in food} == food
    food_best = best_step(food_long, RICE_REBOUND)
    rows = [
        ("最低賃金", "公明", "2029年度に1,500円", growth(wage[2026], 1500, 3), wage_avg, WAGE_BEST),
        ("食料自給率", "参政", "10年で2倍", yearly(food[2025], 2 * food[2025], 10), food_avg, food_best),
        ("食料自給率", "参政", "2050年に100%", yearly(food[2025], 100, 25), food_avg, food_best),
        ("再エネの割合", "れいわ", "2030年に70%", yearly(re_[2024], 70, 6), re_avg, best_step(re_)),
        ("再エネの割合", "共産", "2035年度に80%", yearly(re_[2024], 80, 11), re_avg, best_step(re_)),
        ("再エネの割合", "共産", "2040年度に100%", yearly(re_[2024], 100, 16), re_avg, best_step(re_)),
        ("再エネの割合", "立憲・れいわ", "2050年に100%", yearly(re_[2024], 100, 26), re_avg, best_step(re_)),
        ("再エネの割合", "国民", "2030年代に40%", yearly(re_[2024], 40, 15), re_avg, best_step(re_)),
        ("再エネの割合", "国の目標", "2030年度に36%", yearly(re_[2024], 36, 6), re_avg, best_step(re_)),
        ("温室効果ガス", "れいわ", "2030年に70%減", yearly(cut[2024], 70, 6), cut_avg, best_step(cut)),
        ("温室効果ガス", "共産", "2035年度に75%減", yearly(cut[2024], 75, 11), cut_avg, best_step(cut)),
        ("温室効果ガス", "維新・国の目標", "2030年度に46%減", yearly(cut[2024], 46, 6), cut_avg, best_step(cut)),
        ("温室効果ガス", "自民・立憲・公明・国民・維新・れいわ・みらい", "2050年に実質ゼロ", yearly(cut[2024], 100, 26), cut_avg, best_step(cut)),
    ]
    speed = [dict(zip(("topic", "party", "goal", "need", "average", "best"), r)) | {"ratio": r[3] / r[5], "verdict": verdict(*r[3:])}
             for r in rows]
    food_point = 4.3 / 7
    under18, people = 13.11 + 5.526 * 3 / 5, 122.85  # 百万人。15〜17歳は15〜19歳の5分の3とみなす
    under16 = 13.11 + 5.526 / 5
    money = {
        "消費税を一律5%": vat_loss(26.688, food_point, 5, 5), "消費税をゼロ": vat_loss(26.688, food_point, 0, 0),
        "食料品だけゼロ": vat_loss(26.688, food_point, 10, 0), "一律8%": vat_loss(26.688, food_point, 8, 8),
        "子どもに月3万円": under18 * 0.36, "子どもに月1.5万円": under18 * 0.18, "15歳までに月10万円": under16 * 1.2,
        "全員に10万円": people * 0.1, "全員に2万円": people * 0.02,
    }
    other = {"最低賃金の平均の伸び": wage_avg, "1500円まで": years_at(wage[2026], 1500, wage_avg), "1700円まで": years_at(wage[2026], 1700, wage_avg),
             "再エネ100%まで": (100 - re_[2024]) / re_avg}
    (HERE / "result.json").write_text(json.dumps({"speed": speed, "money": money, "other": other}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for r in speed:
        print(f"{r['topic']} {r['party']} {r['goal']}: 必要{r['need']:.2f} 平均{r['average']:.2f} 最高{r['best']:.2f} {r['ratio']:.2f}倍 {r['verdict']}")
    print({k: round(v, 2) for k, v in (money | other).items()})


if __name__ == "__main__":
    main()
