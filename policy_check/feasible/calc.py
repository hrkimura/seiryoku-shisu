"""約束に必要な速さと費用を、公的統計から計算して result.json に書く。"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import own_cost

HERE = Path(__file__).resolve().parent
CUTS = ("温室効果ガス", "エネルギー消費")
GHG_BASE = 1394          # 2013年度の排出量(百万トン)。削減目標は、この値に対する排出・吸収量で測る


def yearly(now: float, goal: float, years: int) -> float:
    """毎年同じ幅で進むときの、1年あたりの幅。"""
    return (goal - now) / years


def growth(now: float, goal: float, years: int) -> float:
    """毎年同じ率で伸びるときの、1年あたりの率(%)。"""
    return 100 * ((goal / now) ** (1 / years) - 1)


def years_at(now: float, goal: float, rate: float) -> float:
    """毎年 rate% で伸びるとき、goal に届くまでの年数。"""
    return math.log(goal / now) / math.log(1 + rate / 100)


def best_step(series: dict[int, float], kind: str = "幅", down: bool = False, skip: frozenset[int] = frozenset(), since: int = 0) -> float:
    """目標の向きに一番大きく動いたときの、1年あたりの幅か率。調査が毎年でなければ、調査の間の1年あたり。

    skip の年で終わる区間と、since より前に終わる区間は数えない。
    """
    step = growth if kind == "率" else yearly
    years = sorted(series)
    return max((-1 if down else 1) * step(series[p], series[y], y - p) for p, y in zip(years, years[1:]) if y not in skip and y >= since)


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


def read(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def percent_cut(series: dict[int, float], base: float) -> dict[int, float]:
    return {y: 100 * (1 - v / base) for y, v in series.items()}


def speeds(goals: list[dict[str, str]], indicators: dict[str, dict[str, str]], series: dict[str, dict[int, float]]) -> list[dict]:
    """約束ごとの、必要な速さと過去最高の速さ。recent は、過去最高を直近10年に限ったもの。rebound は、反動の年も過去最高に数えたもの。"""
    out = []
    for g in goals:
        i, s = indicators[g["indicator"]], series[g["indicator"]]
        last = int(i["now_year"] or max(s))
        now, target, years = float(i["now"] or s[last]), float(g["target"]), int(g["deadline"]) - last
        down, skip = target < now, frozenset(map(int, i["skip"].split()))
        need = abs((growth if i["kind"] == "率" else yearly)(now, target, years))
        best = float(i["best"] or best_step(s, i["kind"], down, skip))
        recent = float(i["best_recent"] or best_step(s, i["kind"], down, skip, max(s) - 9))
        rebound = float(i["best"] or best_step(s, i["kind"], down))
        out.append({"topic": g["indicator"], "party": g["party"], "goal": g["goal"], "deadline": int(g["deadline"]), "kind": i["kind"],
                    "need": need, "best": best, "ratio": need / best, "recent": need / recent, "as_rate": need / best, "rebound": need / rebound})
        # 削減率と、減らす約束(ゼロまで減らすものは率で測れない)は、幅のまま
        if i["kind"] == "幅" and not down and g["indicator"] not in CUTS:
            out[-1]["as_rate"] = growth(now, target, years) / best_step({y: v for y, v in s.items() if v > 0}, "率", False, skip)
    return out


def main() -> None:
    s = load(HERE / "series.csv")
    s["温室効果ガス"] = percent_cut(s["温室効果ガス"], GHG_BASE)
    s["エネルギー消費"] = percent_cut(s["エネルギー消費"], s["エネルギー消費"][2013])
    wage, re_ = s["最低賃金"], s["再エネの割合"]
    speed = speeds(read("goals.csv"), {i["name"]: i for i in read("indicators.csv")}, s)
    wage_avg, re_avg = growth(wage[2016], wage[2026], 10), yearly(re_[2014], re_[2024], 10)
    food_point = 4.3 / 7
    under18, people = 13.11 + 5.526 * 3 / 5, 122.85  # 百万人。15〜17歳は15〜19歳の5分の3とみなす
    under3 = 2.13  # 2026年4月1日、総務省統計局 統計トピックスNo.148
    under16 = 13.11 + 5.526 / 5
    money = {
        "消費税を一律5%": vat_loss(26.688, food_point, 5, 5), "消費税をゼロ": vat_loss(26.688, food_point, 0, 0),
        "食料品だけゼロ": vat_loss(26.688, food_point, 10, 0), "一律8%": vat_loss(26.688, food_point, 8, 8),
        "子どもに月3万円": under18 * 0.36, "子どもに月1.5万円": under18 * 0.18, "15歳までに月10万円": under16 * 1.2, "児童手当": under18 * 0.12 + under3 * 0.06,
        "全員に10万円": people * 0.1, "全員に2万円": people * 0.02,
    }
    money |= own_cost.money(money["消費税を一律5%"])
    other = {"最低賃金の平均の伸び": wage_avg, "1500円まで": years_at(wage[2026], 1500, wage_avg), "1700円まで": years_at(wage[2026], 1700, wage_avg),
             "再エネ100%まで": (100 - re_[2024]) / re_avg,
             "再エネの国の目標36%": yearly(re_[2024], 36, 6) / best_step(re_)}
    (HERE / "result.json").write_text(json.dumps({"speed": speed, "money": money, "other": other}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for r in sorted(speed, key=lambda r: r["ratio"]):
        print(f"{r['party']} {r['topic']} {r['goal']}: 必要{r['need']:.2f} 最高{r['best']:.2f} {r['ratio']:.2f}倍(直近10年なら{r['recent']:.2f}倍)")
    print({k: round(v, 2) for k, v in (money | other).items()})


if __name__ == "__main__":
    main()
