"""「事実」の文を、ほぼ同じものをまとめ、前後の文脈(党名は伏せる)を付けて items_*.txt に分ける。"""
import difflib
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "compare"), str(HERE.parent)]
import claims  # noqa: E402
from prepare import flat, load_labels, source  # noqa: E402

WIDTH = 220


def core(s: str) -> str:
    return re.sub(r"[\s\W_]|参考", "", re.sub(r"https?://[!-~]+", "", s))


def group(items: list[tuple[str, str, str]], ratio: float = 0.8) -> list[list[str]]:
    """(key, 党, 文) を、同じ党のほぼ同じ文どうしでまとめる。"""
    out: list[tuple[str, str, list[str]]] = []
    for key, party, s in items:
        c = core(s)
        for p, head, keys in out:
            if p == party and (c in head or head in c or difflib.SequenceMatcher(None, c, head, autojunk=False).ratio() >= ratio):
                keys.append(key)
                break
        else:
            out.append((party, c, [key]))
    return [keys for _, _, keys in out]


def main(parts: int = 2) -> None:
    src, labels = source(), load_labels(HERE.parent / "compare" / "labels.txt")
    texts = {d: flat(claims.drop_furniture((claims.RAW / d).read_text("utf-8", "ignore"))) for d in {r["doc"] for r in src.values()}}
    facts = [k for k in sorted(labels) if "F" in labels[k]]
    groups = group([(k, src[k]["party"], src[k]["sentence"]) for k in facts])
    random.Random(20261228).shuffle(groups)
    lines = []
    for keys in groups:
        r = src[keys[0]]
        s, t = flat(r["sentence"]), texts[r["doc"]]
        i = t.find(s)
        a, b = (t[max(0, i - WIDTH):i], t[i + len(s):i + len(s) + WIDTH]) if i >= 0 else ("", "")
        line = claims.mask(f"◆{keys[0]} [{r['election'][:4]}年] …{a}【{r['sentence']}】{b}…")
        lines.append(re.sub(r"https?://[!-~]+", "URL", line))
    (HERE / "groups.txt").write_text("\n".join(" ".join(g) for g in groups) + "\n", "utf-8")
    for n in range(parts):
        (HERE / f"items_{n + 1}.txt").write_text("\n".join(lines[n::parts]) + "\n", "utf-8")
    print(len(facts), len(groups), [sum(map(len, lines[n::parts])) for n in range(parts)])


if __name__ == "__main__":
    main()
