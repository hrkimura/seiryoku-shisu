"""cost_table.csv(お金のかかる約束の費用と財源)を読む。"""
import csv
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = re.compile(r"(\S+?)([◎○△×])")


def load() -> list[dict[str, str]]:
    with (HERE / "cost_table.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cells(rows: list[dict[str, str]]) -> list[tuple[dict[str, str], dict[str, str]]]:
    """(行, 党→印)。funding が空の行は、本文だけで扱う約束なので出さない。"""
    return [(r, dict(MARK.findall(r["funding"]))) for r in rows if r["funding"]]


def marks(rows: list[dict[str, str]]) -> Counter:
    return Counter(re.findall(r"[◎○△×]", " ".join(r["funding"] for r in rows)))


def on_debt(rows: list[dict[str, str]]) -> list[tuple[str, str]]:
    """国債でまかなうと書いた(約束, 党)。財源の印がない党が混じっていれば止める。"""
    out = [(r["promise"], p) for r in rows for p in r["debt"].split()]
    known = {(r["promise"], p) for r, got in cells(rows) for p in got}
    if not set(out) <= known:
        raise ValueError(f"財源の印がない: {sorted(set(out) - known)}")
    return out


def unassigned(rows: list[dict[str, str]], topics: dict[str, dict[str, list[str]]]) -> set[str]:
    """表にある題目の約束のうち、どの行にも割り当てていないもの。"""
    done = {c for r in rows for c in r["ids"].split()}
    return {c for t in {r["topic"] for r in rows} for ids in topics[t].values() for c in ids} - done


if __name__ == "__main__":
    print(marks(load()))
