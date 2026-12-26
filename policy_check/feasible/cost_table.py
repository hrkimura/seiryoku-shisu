"""cost_table.csv から、記事の表1(費用と財源)を作る。"""
import csv
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
HEADER = "| 約束 | 年の費用 | 財源の記述 |\n|---|---|---|\n"


def load() -> list[dict[str, str]]:
    with (HERE / "cost_table.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def markdown(rows: list[dict[str, str]]) -> str:
    """funding が空の行は、本文だけで扱う約束なので表に出さない。"""
    return HEADER + "".join(f"| {r['promise']} | {r['cost']} | {r['funding']} |\n" for r in rows if r["funding"])


def marks(rows: list[dict[str, str]]) -> Counter:
    return Counter(re.findall(r"[◎○△×]", " ".join(r["funding"] for r in rows)))


def unassigned(rows: list[dict[str, str]], topics: dict[str, dict[str, list[str]]]) -> set[str]:
    """表にある題目の約束のうち、どの行にも割り当てていないもの。"""
    done = {c for r in rows for c in r["ids"].split()}
    return {c for t in {r["topic"] for r in rows} for ids in topics[t].values() for c in ids} - done


if __name__ == "__main__":
    print(markdown(load()), marks(load()))
