"""facts_src.txt から facts.csv を作る。標本の全件に照合の行がなければ失敗させる。"""
import sys
from collections import Counter

from core import verdict
from prepare import HERE, read, write

REASONS = {"統計なし", "何を指すか不明", "出典に届かず"}
COLS = ["key", "n", "claim", "value", "kind", "stat", "verdict", "err", "url", "asof", "reason", "note"]


def build(lines: list[str], sample: set[str]) -> list[dict]:
    rows, seen = [], Counter()
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        p = [x.strip() for x in line.split("|")]
        if len(p) != 9:
            raise ValueError(f"列の数が違う: {line}")
        key, claim, value, kind, stat, url, asof, reason, note = p
        if key not in sample:
            raise ValueError(f"標本にない: {key}")
        seen[key] += 1
        if seen[key] > 3:
            raise ValueError(f"1文に4つ以上の主張: {key}")
        if bool(stat) == bool(reason):
            raise ValueError(f"統計値と理由はどちらか一方だけ: {line}")
        if stat:
            if not url or not asof:
                raise ValueError(f"出典か時点がない: {line}")
            v, e = verdict(value, kind, float(stat))
            err = f"{e:.6f}"
        else:
            if reason not in REASONS:
                raise ValueError(f"理由が決めた3つにない: {line}")
            v, err = "判定できない", ""
        rows.append(dict(zip(COLS, [key, seen[key], claim, value, kind, stat, v, err, url, asof, reason, note])))
    if lack := sample - set(seen):
        raise ValueError(f"照合していない文が {len(lack)}件: {sorted(lack)[:5]}")
    return rows


if __name__ == "__main__":
    rows = build((HERE / "facts_src.txt").read_text().splitlines(), set((HERE / "facts_sample.txt").read_text().split()))
    write(HERE / "facts.csv", rows, COLS)
    print(len(rows), Counter(r["verdict"] for r in rows), Counter(r["reason"] for r in rows if r["reason"]))
    print("合わない:", *(f'{r["key"]} {r["claim"]} 統計{r["stat"]}' for r in rows if r["verdict"] == "合わない"), sep="\n  ")
