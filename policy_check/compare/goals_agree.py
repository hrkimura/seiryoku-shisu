"""目標100件(種 20261227 で無作為)の財源・工程を、基準だけを渡した別のエージェントが判定した結果との一致率。"""
import json
from collections import Counter

from core import kappa
from prepare import HERE, source
from result import load_goals

SIDES = {"どちらかあり": lambda g: g != "-", "前後400字だけ": lambda g: g not in "-f",
         "財源": lambda g: "f" in g.lower(), "工程": lambda g: "T" in g}


def compare(a: dict[str, str], b: dict[str, str]) -> dict[str, dict]:
    if not set(b) <= set(a):
        raise ValueError("最初の判定にないIDがある")
    out = {}
    for name, f in SIDES.items():
        x, y = [f(a[k]) for k in sorted(b)], [f(b[k]) for k in sorted(b)]
        out[name] = {"n": len(b), "agree": sum(p == q for p, q in zip(x, y)) / len(b), "kappa": kappa(x, y),
                     "first": sum(x), "second": sum(y)}
    return out


if __name__ == "__main__":
    a, b = (load_goals((HERE / f).read_text("utf-8").splitlines()) for f in ("goals.txt", "goals_second.txt"))
    r = compare(a, b)
    (HERE / "goals_agreement.json").write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for k, v in r.items():
        print(k, v)
    src, f = source(), SIDES["どちらかあり"]
    n, p, q = Counter(), Counter(), Counter()
    for k in b:
        party = src[k]["party"]
        n[party] += 1
        p[party] += f(a[k])
        q[party] += f(b[k])
    print({x: (n[x], p[x], q[x]) for x in n})
