"""確かめた結果を党ごとに集計する。選んだ文の漏れと、原本の画像を見ていない文字認識の文があれば失敗する。"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "compare"), str(HERE.parent)]

COLS = ["key", "verdict", "claim", "result", "reveal", "source", "quote", "note"]
VERDICTS = ("ひっくり返る", "弱まる", "変わらない", "確かめられない")


def parse(lines: list[str], ncol: int) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for line in lines:
        p = [x.strip() for x in line.split("|")]
        if len(p) != ncol or p[1] not in VERDICTS or p[0] in out:
            raise ValueError(f"行が正しくない: {line[:60]}")
        out[p[0]] = p
    return out


def merge(raw: dict[str, list[str]], over: dict[str, list[str]], chosen: list[str]) -> dict[str, dict]:
    if set(raw) != set(chosen):
        raise ValueError(f"確かめた文が選んだ文と違う: {sorted(set(raw) ^ set(chosen))}")
    if not set(over) <= set(raw):
        raise ValueError("直す対象が結果にない")
    out = {}
    for k in chosen:
        r = dict(zip(COLS, raw[k]))
        out[k] = r | {"original": r["verdict"], "override_reason": ""}
        if k in over:
            out[k] |= {"verdict": over[k][1], "override_reason": over[k][2]}
    return out


def unseen(chosen: list[str], doc: dict[str, str], ocr_docs: set[str], seen: set[str]) -> list[str]:
    return [k for k in chosen if doc[k] in ocr_docs and k not in seen]


def by_party(rows: dict[str, dict], party: dict[str, str]) -> dict[str, dict[str, int]]:
    c = Counter((party[k], r["verdict"]) for k, r in rows.items())
    return {p: {v: c[p, v] for v in VERDICTS} for p in sorted({party[k] for k in rows})}


def kind_counts(kinds: dict[str, dict[str, str]]) -> dict[str, dict[str, int]]:
    """党ごとに、事実(F)と目標(G)を含む文を数える。"""
    c = Counter((p, x) for d in kinds.values() for p, v in d.items() for x in set(v) & {"F", "G"})
    return {p: {"F": c[p, "F"], "G": c[p, "G"]} for p in sorted({p for p, _ in c})}


def starts_with_decline(series: dict[int, float], end: int) -> list[int]:
    """どの年を起点にすると、end の値が起点より小さく見えるか。"""
    return [y for y in sorted(series) if y < end and series[end] < series[y]]


def in_prices_of(series: dict[int, float], cpi: dict[int, float], base: int) -> dict[int, float]:
    return {y: round(v * cpi[base] / cpi[y], 1) for y, v in series.items()}


def shares(counts: dict[str, int], least: int) -> dict[str, float] | None:
    """内訳の割合(%)。合計がleast件に満たなければ、割合は誤解を招くのでNone。"""
    total = sum(counts.values())
    return {k: 100 * v / total for k, v in counts.items()} if total >= least else None


def main() -> None:
    from prepare import load_labels, source
    from select_checks import combine, load

    src = source()
    lines = lambda n: (HERE / n).read_text("utf-8").splitlines()  # noqa: E731
    keys = [g.split()[0] for g in lines("groups.txt")]
    screened = combine(load(lines("screen_a.txt")), load(lines("screen_b.txt")), keys)
    chosen = [k for k in keys if screened[k]["score"] >= 2]
    rows = merge(parse(lines("checked_raw.txt") + lines("checked_rest_raw.txt"), 8), parse(lines("overrides.txt"), 3), chosen)
    ocr = {d.name for d in (HERE.parent / "manifestos" / "ocr_pages").iterdir()}
    with open(HERE.parent / "compare" / "ocr_fixed.csv", encoding="utf-8") as f:
        seen = set(lines("image_checked.txt")) | {r["key"] for r in csv.DictReader(f)}
    left = unseen(chosen, {k: src[k]["doc"].removesuffix(".txt") for k in chosen}, ocr, seen)
    if left:
        raise SystemExit(f"原本の画像を見ていない: {left}")
    party = {k: src[k]["party"] for k in chosen}
    table = by_party(rows, party)
    with open(HERE / "tax_revenue.csv", encoding="utf-8") as f:
        tax = {int(r["year"]): round(float(r["income"]) + float(r["corporate"]), 1) for r in csv.DictReader(f)}
    with open(HERE / "cpi_fiscal.csv", encoding="utf-8") as f:
        real = in_prices_of(tax, {int(r["year"]): float(r["cpi"]) for r in csv.DictReader(f)}, 2023)
    kinds = {k: {src[k]["party"]: v} for k, v in load_labels(HERE.parent / "compare" / "labels.txt").items()}
    out = {"read": dict(Counter(src[k]["party"] for k in keys)), "kinds": kind_counts(kinds), "total": {v: sum(t[v] for t in table.values()) for v in VERDICTS}, "party": table,
           "tax_starts_with_decline": starts_with_decline(tax, 2023), "tax_starts": len(tax) - 1,
           "tax_real_starts_with_decline": starts_with_decline(real, 2023), "tax_real": real}
    (HERE / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", "utf-8")
    with open(HERE / "checked.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["key", "party", "election", *COLS[1:], "original", "override_reason"])
        w.writeheader()
        w.writerows({"party": party[k], "election": src[k]["election"], **r} for k, r in rows.items())
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
