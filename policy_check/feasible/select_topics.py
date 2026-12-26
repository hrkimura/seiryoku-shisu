"""topics.txt の題目を、約束を書いた党の数、文の数の順に並べ、4党以上のものを選ぶ。

added.csv は、文字認識が崩れて数字として拾えなかった約束。
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEAST = 4


def parse(text: str) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, body = line.split("|")
        if name in out:
            raise ValueError(f"{name} が2回ある")
        out[name] = {p: ids.split(",") for p, ids in (part.split(":") for part in body.split(";"))}
    return out


def wrong(topics: dict, party: dict[str, str], goals: set[str]) -> list[str]:
    """党が違う、または数字の約束ではない文。"""
    return [f"{t} {p} {c}" for t, ps in topics.items() for p, ids in ps.items() for c in ids
            if party.get(c) != p or c not in goals]


def ranked(topics: dict) -> list[tuple[str, int, int]]:
    rows = [(t, len(ps), sum(map(len, ps.values()))) for t, ps in topics.items()]
    return sorted(rows, key=lambda r: (-r[1], -r[2]))


def add(topics: dict, rows: list[dict[str, str]], docs: dict[str, str]) -> None:
    """拾えなかった約束を題目に足す。引用が公約の文書になければ失敗させる。"""
    for r in rows:
        if r["quote"] not in docs[r["doc"]]:
            raise ValueError(f"{r['doc']} に「{r['quote']}」がない")
        topics[r["topic"]].setdefault(r["party"], []).append(r["doc"])


def main() -> None:
    sys.path[:0] = [str(HERE.parent), str(HERE.parent / "compare")]
    from prepare import source

    topics = parse((HERE / "topics.txt").read_text("utf-8"))
    src = source()
    labels = dict(ln.split() for ln in (HERE.parent / "compare" / "labels.txt").read_text("utf-8").splitlines() if ln.strip())
    if bad := wrong(topics, {k: r["party"] for k, r in src.items()}, {k for k, v in labels.items() if "G" in v}):
        raise SystemExit("\n".join(bad))
    with (HERE / "added.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    raw = HERE.parent / "manifestos" / "raw"
    add(topics, rows, {r["doc"]: re.sub(r"\s+", "", (raw / r["doc"]).read_text("utf-8")) for r in rows})
    for i, (t, n, m) in enumerate(ranked(topics), 1):
        print(f"{i:2} {'採' if n >= LEAST else '−'} {t} {n}党 {m}文")


if __name__ == "__main__":
    main()
