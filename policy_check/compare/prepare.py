"""判定用の番号を付け直し、党名を画面に出さずに、党ごとの標本と文書の周りの文を作る。

python3 prepare.py items          判定する文に c0001〜 の番号を付ける
python3 prepare.py facts          党ごとに事実の主張を抜き出す
python3 prepare.py ocr            文字認識の文書から来た F・G の一覧(別のエージェント用)
python3 prepare.py context        目標の前後の文と「財源」の段落
"""
from __future__ import annotations

import csv
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import claims  # noqa: E402
from core import valid_label  # noqa: E402

SEED = 20261226
MAX_FACTS = 20


def read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def load_labels(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text("utf-8").split("\n"):
        if not line.strip():
            continue
        key, label = line.split()
        if not valid_label(label):
            raise ValueError(f"{key}: ラベル {label} は使えない")
        if key in out:
            raise ValueError(f"{key} が2回ある")
        out[key] = label
    return out


def check_complete(expected, labels) -> None:
    missing, extra = set(expected) - set(labels), set(labels) - set(expected)
    if missing or extra:
        raise ValueError(f"未判定 {len(missing)} 件 {sorted(missing)[:10]}、対象にない {len(extra)} 件 {sorted(extra)[:10]}")


def number(blind: list[dict]) -> list[dict]:
    return [{"key": f"c{i:04d}", "id": r["id"], "sentence": r["sentence"]} for i, r in enumerate(blind, 1)]


def sample_facts(labels: dict[str, str], party: dict[str, str], cap: int = MAX_FACTS, seed: int = SEED) -> list[str]:
    groups: dict[str, list[str]] = {}
    for k in sorted(labels):
        if "F" in labels[k]:
            groups.setdefault(party[k], []).append(k)
    rng = random.Random(seed)
    out = [k for p in sorted(groups) for k in (rng.sample(groups[p], cap) if len(groups[p]) > cap else groups[p])]
    return sorted(out)


def flat(s: str) -> str:
    return re.sub(r"\s+", "", claims.norm(s))


def around(text: str, sentence: str, width: int = 400) -> str | None:
    """空白を除いた文書の中で文を探し、前後 width 字を返す。"""
    s = flat(sentence)
    i = text.find(s)
    if i < 0:
        return None
    return text[max(0, i - width):i] + "【" + s + "】" + text[i + len(s):i + len(s) + width]


def funding(text: str, width: int = 150) -> list[str]:
    """「財源」の前後。重なるものは1つにつなぐ。"""
    spans: list[list[int]] = []
    for m in re.finditer("財源", text):
        a, b = max(0, m.start() - width), m.end() + width
        if spans and a <= spans[-1][1]:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    return [text[a:b] for a, b in spans]


def source() -> dict[str, dict]:
    by_id = {r["id"]: r for r in read(ROOT / "output" / "claims.csv")}
    return {r["key"]: by_id[r["id"]] for r in read(HERE / "key.csv")}


def main(cmd: str) -> None:
    if cmd == "items":
        rows = number(read(ROOT / "output" / "claims_blind.csv"))
        write(HERE / "key.csv", [{"key": r["key"], "id": r["id"]} for r in rows], ["key", "id"])
        write(HERE / "items.csv", [{"key": r["key"], "sentence": r["sentence"]} for r in rows], ["key", "sentence"])
        pick = sorted(random.Random(SEED).sample([r["key"] for r in rows], 200))
        (HERE / "double.txt").write_text("\n".join(pick) + "\n", "utf-8")
        print(len(rows), "件")
        return
    items = {r["key"]: r["sentence"] for r in read(HERE / "items.csv")}
    labels = load_labels(HERE / "labels.txt")
    check_complete(items, labels)
    src = source()
    if cmd == "facts":
        keys = sample_facts(labels, {k: r["party"] for k, r in src.items()})
        (HERE / "facts_sample.txt").write_text("\n".join(keys) + "\n", "utf-8")
        print(sum("F" in v for v in labels.values()), "件の事実の主張から", len(keys), "件")
    elif cmd == "ocr":
        ocr = {Path(r["file"]).stem for r in read(ROOT / "manifestos" / "ocr_log.csv")}
        rows = [{"key": k, "doc": src[k]["doc"], "label": labels[k], "sentence": src[k]["sentence"]}
                for k in sorted(labels) if set(labels[k]) & set("FG") and Path(src[k]["doc"]).stem in ocr]
        write(HERE / "ocr_todo.csv", rows, ["key", "doc", "label", "sentence"])
        print(len(rows), "件")
    elif cmd == "context":
        texts = {d: flat(claims.drop_furniture((claims.RAW / d).read_text("utf-8", "ignore")))
                 for d in {r["doc"] for r in src.values()}}
        code = {d: f"d{i:02d}" for i, d in enumerate(random.Random(SEED).sample(sorted(texts), len(texts)), 1)}
        rows, lost = [], 0
        for k in sorted(labels):
            if "G" not in labels[k]:
                continue
            c = around(texts[src[k]["doc"]], src[k]["sentence"])
            lost += c is None
            rows.append({"key": k, "doc": code[src[k]["doc"]], "context": claims.mask(c or "")})
        write(HERE / "goals_context.csv", rows, ["key", "doc", "context"])
        write(HERE / "funding.csv", [{"doc": code[d], "text": claims.mask(t)} for d in sorted(texts, key=code.get)
                                     for t in funding(texts[d])], ["doc", "text"])
        print(len(rows), "件、文書の中で見つからない文", lost, "件")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
