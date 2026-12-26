"""2つの判定者の拾い出しを合わせ、党ごとに確かめるものを選ぶ(RULES.md の2節)。"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "compare"), str(HERE.parent)]
from core import kappa  # noqa: E402
from prepare import source  # noqa: E402

COLS = ["key", "score", "type", "impression", "change", "why"]
MAX_PER_PARTY = 6


def load(lines: list[str]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in lines:
        if not line.strip():
            continue
        p = [x.strip() for x in line.split("|")]
        if p[0] in out or not (len(p) == 2 and p[1] == "0" or len(p) == 6 and p[1] in "123" and p[2] in "ABCDEFG"):
            raise ValueError(f"行が正しくない: {line}")
        out[p[0]] = dict(zip(COLS, p + [""] * (6 - len(p)))) | {"score": int(p[1])}
    return out


def combine(a: dict[str, dict], b: dict[str, dict], keys: list[str]) -> dict[str, dict]:
    """両方が見た文は、点の低い方を採る(一方だけが強く怪しんだものは控えめに扱う)。"""
    if set(a) | set(b) != set(keys):
        raise ValueError("見ていない文か、対象にない文がある")
    return {k: min((x[k] for x in (a, b) if k in x), key=lambda r: r["score"]) for k in keys}


def pick(rows: dict[str, dict], party: dict[str, str], seed: int = 20261228) -> list[str]:
    order = sorted(rows)
    random.Random(seed).shuffle(order)
    out, n = [], Counter()
    for k in sorted(order, key=lambda k: -rows[k]["score"]):
        if rows[k]["score"] >= 2 and n[party[k]] < MAX_PER_PARTY:
            n[party[k]] += 1
            out.append(k)
    return out


def main() -> None:
    a, b = (load((HERE / f"screen_{x}.txt").read_text("utf-8").splitlines()) for x in "ab")
    keys = [g.split()[0] for g in (HERE / "groups.txt").read_text().splitlines()]
    rows, src = combine(a, b, keys), source()
    party = {k: src[k]["party"] for k in keys}
    both = sorted(set(a) & set(b))
    s = [(a[k]["score"], b[k]["score"]) for k in both]
    agree = {"n": len(both), "picked2_agree": sum((x >= 2) == (y >= 2) for x, y in s) / len(s),
             "picked2_kappa": kappa([x >= 2 for x, _ in s], [y >= 2 for _, y in s]),
             "within1": sum(abs(x - y) <= 1 for x, y in s) / len(s)}
    chosen = pick(rows, party)
    summary = {p: {"n": sum(party[k] == p for k in keys), **{str(i): sum(party[k] == p and rows[k]["score"] == i for k in keys) for i in range(4)},
                   "checked": sum(party[k] == p for k in chosen)} for p in sorted(set(party.values()))}
    (HERE / "screen_summary.json").write_text(json.dumps({"agreement": agree, "party": summary}, ensure_ascii=False, indent=1) + "\n", "utf-8")
    with open(HERE / "checks.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        w.writerows(rows[k] for k in chosen)
    print(agree)
    for p, v in summary.items():
        print(p, v)


if __name__ == "__main__":
    main()
