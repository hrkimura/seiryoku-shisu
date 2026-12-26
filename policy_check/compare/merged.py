"""目標の前後400字を文書ごとに重ならないようにつなぎ、読むための1つのファイルにする(党名は伏せる)。"""
import random
import re
from pathlib import Path

from prepare import HERE, SEED, claims, flat, funding, load_labels, source


def merge(text: str, hits: dict[str, tuple[int, int]], width: int = 400) -> list[str]:
    """hits は key→文の位置。つないだ区間に [key> 文 <] の印を入れて返す。"""
    spans: list[list[int]] = []
    for a, b in sorted(hits.values()):
        lo, hi = max(0, a - width), min(len(text), b + width)
        if spans and lo <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], hi)
        else:
            spans.append([lo, hi])
    marks: dict[int, str] = {}
    for k, (a, b) in sorted(hits.items(), key=lambda x: x[1]):
        marks[a] = marks.get(a, "") + f"[{k}>"
        marks[b] = "<]" + marks.get(b, "")
    out = []
    for lo, hi in spans:
        cuts = [p for p in sorted(marks) if lo <= p <= hi]
        s, last = "", lo
        for p in cuts:
            s += text[last:p] + marks[p]
            last = p
        out.append(s + text[last:hi])
    return out


def main() -> None:
    src, labels = source(), load_labels(HERE / "labels.txt")
    texts = {d: flat(claims.drop_furniture((claims.RAW / d).read_text("utf-8", "ignore")))
             for d in {r["doc"] for r in src.values()}}
    order = random.Random(SEED).sample(sorted(texts), len(texts))
    out, n = [], 0
    for i, d in enumerate(order, 1):
        hits = {}
        for k in sorted(labels):
            if "G" in labels[k] and src[k]["doc"] == d:
                s = flat(src[k]["sentence"])
                p = texts[d].index(s)
                hits[k] = (p, p + len(s))
        n += len(hits)
        out.append(f"##### d{i:02d} 目標{len(hits)}件")
        out += ["- 財源: " + claims.mask(t) for t in funding(texts[d], 90)]
        out += ["= " + claims.mask(t) for t in merge(texts[d], hits)]
    (Path(HERE) / "goals_read.txt").write_text("\n".join(re.sub(r"https?://[!-~]+", "URL", x) for x in out) + "\n", "utf-8")
    print(n, sum(map(len, out)))


if __name__ == "__main__":
    main()
