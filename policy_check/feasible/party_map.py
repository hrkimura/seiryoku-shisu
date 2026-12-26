"""財源の書き方と速さを、それぞれの物差しの中の順位(0〜1)に直し、党ごとの平均を party_map.json に書く。

2つは足さない。向きの違う党が打ち消し合い、重みを決める根拠もないため。
"""
from __future__ import annotations

import json
from pathlib import Path

import cost_table

HERE = Path(__file__).resolve().parent
ORDER = "×△○◎"


def percentile(values: list[float]) -> list[float]:
    """自分より小さい値の割合。同じ値は半分と数える。"""
    return [(sum(v < x for v in values) + sum(v == x for v in values) / 2) / len(values) for x in values]


def by_party(pairs: list[tuple[str, float]]) -> dict[str, dict[str, float]]:
    """党ごとの順位の平均と件数。値は大きいほど良い向きにそろえて渡す。"""
    out: dict[str, list[float]] = {}
    for (party, _), p in zip(pairs, percentile([v for _, v in pairs])):
        out.setdefault(party, []).append(p)
    return {q: {"mean": sum(v) / len(v), "n": len(v)} for q, v in out.items()}


def main() -> None:
    speed = json.loads((HERE / "result.json").read_text("utf-8"))["speed"]
    money = by_party([(q, ORDER.index(m)) for _, ms in cost_table.cells(cost_table.load()) for q, m in ms.items()])
    pace = by_party([(r["party"], -r["ratio"]) for r in speed])
    (HERE / "party_map.json").write_text(json.dumps({"財源": money, "速さ": pace}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for q in money:
        print(q, money[q], pace.get(q))


if __name__ == "__main__":
    main()
