"""財源の書き方と速さを、それぞれの物差しの中の順位(0〜1)に直し、党ごとの平均を party_map.json に書く。

2つは足さない。向きの違う党が打ち消し合い、重みを決める根拠もないため。
"""
from __future__ import annotations

import json
from pathlib import Path

from scipy.stats import t

import cost_table

HERE = Path(__file__).resolve().parent
ORDER = "×△○◎"


def percentile(values: list[float]) -> list[float]:
    """自分より小さい値の割合。同じ値は半分と数える。"""
    return [(sum(v < x for v in values) + sum(v == x for v in values) / 2) / len(values) for x in values]


def by_party(pairs: list[tuple[str, float]]) -> dict[str, dict[str, float]]:
    """党ごとの順位の平均、件数、平均の95%の範囲の半分の幅。

    ばらつきは全党で共通とみなし、党の中の散らばりをまとめて見積もる。
    党ごとに見積もると、1件の党は計算できず、印が全部同じ党は幅がゼロになるため。
    財源は大きいほど書き方が細かく、速さは大きいほど必要な速さが急。"""
    out: dict[str, list[float]] = {}
    for (party, _), p in zip(pairs, percentile([v for _, v in pairs])):
        out.setdefault(party, []).append(p)
    mean = {q: sum(v) / len(v) for q, v in out.items()}
    free = len(pairs) - len(out)
    sd = (sum((x - mean[q]) ** 2 for q, v in out.items() for x in v) / free) ** 0.5
    return {q: {"mean": mean[q], "n": len(v), "half": float(t.ppf(0.975, free)) * sd / len(v) ** 0.5} for q, v in out.items()}


def main() -> None:
    speed = json.loads((HERE / "result.json").read_text("utf-8"))["speed"]
    money = by_party([(q, ORDER.index(m)) for _, ms in cost_table.cells(cost_table.load()) for q, m in ms.items()])
    pace = by_party([(r["party"], r["ratio"]) for r in speed])
    (HERE / "party_map.json").write_text(json.dumps({"財源": money, "速さ": pace}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for q in money:
        print(q, money[q], pace.get(q))


if __name__ == "__main__":
    main()
