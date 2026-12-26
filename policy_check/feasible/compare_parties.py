"""必要な速さ÷過去最高の速さを党で比べ、party_result.json に書く。"""
from __future__ import annotations

import json
import math
import random
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED, TIMES, LEAST = 20261226, 20000, 3
# 自民の「2040年までに洋上風力3,000万kWの市場」を導入量と読んだ場合。2024年末0.253GW、一番増えた年で約0.1GW
WIND = (30 - 0.253) / 16 / 0.1


def mean(v: list[float]) -> float:
    return sum(v) / len(v)


def between(groups: list[list[float]]) -> float:
    """党の間のばらつき(平均の差の2乗に件数を掛けて足したもの)。"""
    whole = mean([x for g in groups for x in g])
    return sum(len(g) * (mean(g) - whole) ** 2 for g in groups)


def permutation(groups: list[list[float]], times: int = TIMES) -> float:
    """党の名札を並べ替えて、実際以上のばらつきが出る確率。"""
    rng, pool, real, hits = random.Random(SEED), [x for g in groups for x in g], between(groups), 0
    for _ in range(times):
        rng.shuffle(pool)
        rest = iter(pool)
        hits += between([[next(rest) for _ in g] for g in groups]) >= real - 1e-12
    return (hits + 1) / (times + 1)


def holm(p: dict) -> dict:
    out, top = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        top = max(top, min(1.0, p[k] * (len(p) - i)))
        out[k] = top
    return out


def within(rows: list[dict], times: int = 5000) -> dict:
    """2党以上が約束した指標だけを使い、同じ指標の中で党の名札を並べ替える検定。"""
    topics: dict[str, list[dict]] = {}
    for r in rows:
        topics.setdefault(r["topic"], []).append(r)
    shared = [v for v in topics.values() if len({r["party"] for r in v}) > 1]
    logs = [[math.log(r["ratio"]) for r in v] for v in shared]
    logs = [[x - mean(v) for x in v] for v in logs]
    names = [[r["party"] for r in v] for v in shared]

    def spread() -> float:
        groups: dict[str, list[float]] = {}
        for v, q in zip(logs, names):
            for x, party in zip(v, q):
                groups.setdefault(party, []).append(x)
        return sum(len(g) * mean(g) ** 2 for g in groups.values())

    rng, real, hits = random.Random(SEED), spread(), 0
    for _ in range(times):
        for q in names:
            rng.shuffle(q)
        hits += spread() >= real - 1e-12
    return {"n": sum(map(len, logs)), "p": (hits + 1) / (times + 1)}


def compare(rows: list[dict], key: str = "ratio") -> dict:
    logs: dict[str, list[float]] = {}
    for r in rows:
        logs.setdefault(r["party"], []).append(math.log(r[key]))
    big = [q for q in logs if len(logs[q]) >= LEAST]
    raw = {f"{a} {b}": permutation([logs[a], logs[b]]) for a, b in combinations(big, 2)}
    return {"n": len(rows), "p": permutation(list(logs.values())), "mean": {q: math.exp(mean(v)) for q, v in logs.items()},
            "count": {q: len(v) for q, v in logs.items()}, "over": {q: sum(x > 0 for x in v) for q, v in logs.items()},
            "raw": raw, "pairs": holm(raw)}


def main() -> None:
    rows = json.loads((HERE / "result.json").read_text("utf-8"))["speed"]
    out = {"全部": compare(rows), "直近10年": compare(rows, "recent"),
           "実質ゼロを除く": compare([r for r in rows if r["goal"] != "2050年に実質ゼロ"]),
           "伸び率で測る": compare(rows, "as_rate"), "反動も数える": compare(rows, "rebound"),
           "洋上風力を足す": compare([*rows, {"party": "自民", "ratio": WIND}]), "参政を除く": compare([r for r in rows if r["party"] != "参政"])}
    same = within(rows)
    (HERE / "party_result.json").write_text(json.dumps(out | {"同じ指標の中": same}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for name, r in out.items():
        print(name, r["n"], f"p={r['p']:.4f}", {q: (round(m, 2), r["count"][q], r["over"][q]) for q, m in sorted(r["mean"].items(), key=lambda x: -x[1])})
        print("  補正後 0.05 未満:", {k: round(v, 4) for k, v in r["pairs"].items() if v < 0.05}, "/", len(r["pairs"]), "組")
    print("同じ指標の中", same)


if __name__ == "__main__":
    main()
