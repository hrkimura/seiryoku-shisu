"""約束の費用のうち、公約に書かれた財源で足りず国民が後で払う額を、党ごとに burden.json へ書く。決まりは RULES.md。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEBT = 1304  # 兆円。国と地方の公債等残高、2026年度(内閣府 中長期試算 2026年7月)
DEFICIT = 13.4  # 兆円。同じ試算の国と地方の財政収支の赤字
POTENTIAL_GROWTH = 0.008


def amount(cell: str, money: dict[str, float]) -> float:
    """「3.72」のような数字か、「A-B」のような計算済みの額の名前。"""
    try:
        return float(cell)
    except ValueError:
        first, *rest = cell.split("-")
        return money[first] - sum(money[r] for r in rest)


def burden(items: list[dict[str, str]], funds: list[dict[str, str]], money: dict[str, float]) -> dict[str, dict[str, float]]:
    """cost は書かれた財源を信じない場合、left は全部信じる場合に残る額(兆円)。unknown は額を出せない約束の数。"""
    cost: dict[str, float] = {}
    unknown: dict[str, int] = {}
    for r in items:
        cost.setdefault(r["party"], 0.0)
        unknown.setdefault(r["party"], 0)
        if r["cost"]:
            cost[r["party"]] += amount(r["cost"], money)
        else:
            unknown[r["party"]] += 1
    fund = {r["party"]: float(r["amount"]) for r in funds}
    return {p: {"cost": c, "left": max(0.0, c - fund.get(p, 0.0)), "unknown": unknown[p]} for p, c in cost.items()}


def price_rise(left: float, debt: float = DEBT, growth: float = POTENTIAL_GROWTH) -> float:
    """赤字が left だけのとき、借金のGDP比を保つのに毎年要る物価上昇の全体(%)。今の物価上昇への上乗せではない。"""
    return max(0.0, 100 * (left / debt - growth))


def problems(items: list[dict[str, str]], outside: list[dict[str, str]], party: dict[str, str]) -> list[str]:
    """数字の約束(番号と党)が、数える側か外した側のどちらか1つに入っているか。"""
    seen = [(c, r["party"]) for r in items for c in r["ids"].split()] + [(r["id"], r["party"]) for r in outside]
    ids = [c for c, _ in seen]
    return ([f"漏れ {c}" for c in party if c not in ids] + [f"二重 {c}" for c in sorted(set(ids)) if ids.count(c) > 1]
            + [f"党が違うか対象外 {c}" for c, p in seen if party.get(c) != p])


def read(name: str) -> list[dict[str, str]]:
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    money = json.loads((HERE / "result.json").read_text("utf-8"))["money"]
    parties = burden(read("burden.csv"), read("written_funds.csv"), money)
    (HERE / "burden.json").write_text(json.dumps({"growth": DEBT * POTENTIAL_GROWTH, "two_percent": DEBT * (POTENTIAL_GROWTH + 0.02),
                                                  "parties": parties}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for p, v in parties.items():
        print(p, {k: round(x, 1) for k, x in v.items()}, f"物価{price_rise(v['left']):.1f}% 今の赤字も入れて{price_rise(v['left'] + DEFICIT):.1f}% 1人{v['left'] / 1.2285:.0f}万円")


if __name__ == "__main__":
    main()
