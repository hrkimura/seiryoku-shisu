"""全件が判定済みかを確かめてから党名を戻し、党ごとの指標と順位を result.json に書く(基準は RULES.md)。"""
from __future__ import annotations

import json
from collections import Counter

import numpy as np

import core
from prepare import HERE, SEED, check_complete, claims, flat, load_labels, read, source

MIN_N = 5
SUPPORT = {"-", "F", "f", "T", "FT", "Tf"}


def load_goals(lines: list[str]) -> dict[str, str]:
    """F=前後400字にある財源、f=文書の財源の段落だけにある財源、T=工程、-=どちらもなし。"""
    out: dict[str, str] = {}
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        key, mark = line.split()
        if mark not in SUPPORT:
            raise ValueError(f"{key}: 印 {mark} は使えない")
        if key in out:
            raise ValueError(f"{key} が2回ある")
        out[key] = mark
    return out


def one_sided(value: str, kind: str, stat: float) -> bool:
    if kind == "over":
        return stat >= float(value)
    if kind == "under":
        return stat <= float(value)
    return core.verdict(value, kind, stat)[0] == "合う"


def by_party(party: dict[str, str], labels: dict[str, str], facts: list[dict], goals: dict[str, str]) -> dict[str, dict]:
    out = {}
    for p in sorted(set(party.values())):
        lab = [labels[k] for k in labels if party[k] == p]
        fact = [r for r in facts if party[r["key"]] == p]
        judged = [r for r in fact if r["stat"]]
        goal = [goals[k] for k in goals if party[k] == p]
        out[p] = {
            "n": len(lab),
            "labels": {c: sum(c in x for x in lab) for c in core.MULTI + core.SINGLE},
            "claims": len(fact),
            "reasons": dict(Counter(r["reason"] for r in fact if r["reason"])),
            "err": [float(r["err"]) for r in judged],
            "fit": [r["verdict"] == "合う" for r in judged],
            "fit_one_sided": [one_sided(r["value"], r["kind"], float(r["stat"])) for r in judged],
            "support": [g != "-" for g in goal],
            "support_near": [g not in "-f" for g in goal],
            "funded": ["f" in g.lower() for g in goal],
            "timed": ["T" in g for g in goal],
        }
    return out


def eligible(d: dict[str, dict]) -> list[str]:
    return [p for p in d if len(d[p]["err"]) >= MIN_N and len(d[p]["support"]) >= MIN_N]


def ranking(d: dict[str, dict], fit: str = "fit", support: str = "support") -> dict:
    names = eligible(d)
    data = [(np.array(d[p]["err"]), np.array(d[p][fit], float), np.array(d[p][support], float)) for p in names]
    y = np.array([core.indicators(*x) for x in data])
    rng = np.random.default_rng(SEED)
    smaa, boot = core.smaa(y, rng), core.bootstrap_ranks(data, rng)
    q = lambda r: np.quantile(r, [0.05, 0.5, 0.95], axis=0).T.round(2).tolist()  # noqa: E731
    z = y - y.mean(0)
    sd = y.std(0)
    z = np.divide(z, sd, out=np.zeros_like(z), where=sd > 0)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    return {"party": names, "y": y.round(4).tolist(), "bod": core.bod(y).round(4).tolist(),
            "dominated_by": [[names[j] for j in x] for x in core.dominated(y)],
            "smaa": q(smaa), "smaa_first": (smaa == 1).mean(0).round(3).tolist(),
            "boot": q(boot), "stable": core.stable(boot),
            "pca": (u[:, :2] * s[:2]).round(3).tolist(), "pca_share": (s**2 / (s**2).sum()).round(3).tolist(),
            "pca_loadings": vt[:2].round(3).tolist()}


def wilson(k: int, n: int, z: float = 1.6449) -> tuple[float, float]:
    """割合の90%区間。全件が「合う」の党でも幅が0にならない。"""
    p, z2 = k / n, z * z
    mid, half = p + z2 / (2 * n), z * (p * (1 - p) / n + z2 / (4 * n * n)) ** 0.5
    return round((mid - half) / (1 + z2 / n), 3), round((mid + half) / (1 + z2 / n), 3)


def ratio_ranges(d: dict[str, dict], key: str) -> dict[str, tuple[float, float]]:
    return {p: wilson(sum(d[p][key]), len(d[p][key])) for p in d if d[p][key]}


def main() -> None:
    items = [r["key"] for r in read(HERE / "items.csv")]
    labels, facts = load_labels(HERE / "labels.txt"), read(HERE / "facts.csv")
    goals = load_goals((HERE / "goals.txt").read_text("utf-8").splitlines())
    check_complete(items, labels)
    check_complete((HERE / "facts_sample.txt").read_text().split(), {r["key"] for r in facts})
    check_complete([k for k in labels if "G" in labels[k]], goals)
    src = source()
    check_complete(items, src)
    party = {k: r["party"] for k, r in src.items()}
    d = by_party(party, labels, facts, goals)
    size = Counter()
    for doc, p in {(r["doc"], r["party"]) for r in src.values()}:
        size[p] += len(flat(claims.drop_furniture((claims.RAW / doc).read_text("utf-8", "ignore"))))
    for p in d:
        d[p]["chars"] = size[p]
        d[p]["docs"] = sorted({r["doc"] for r in src.values() if r["party"] == p})
    out = {"party": d, "main": ranking(d), "near_only": ranking(d, support="support_near"),
           "one_sided": ranking(d, fit="fit_one_sided"),
           "ci": {k: ratio_ranges(d, k) for k in ("fit", "support", "support_near")}}
    (HERE / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", "utf-8")
    for p, v in d.items():
        m = lambda k: f"{np.mean(v[k]):.2f}" if v[k] else "—"  # noqa: E731
        print(p, "文", v["n"], "字", v["chars"], v["labels"], "主張", v["claims"], v["reasons"], "判定", len(v["err"]),
              "誤差中央", f"{np.median(v['err']):.4f}" if v["err"] else "—", "合", m("fit"), "片側", m("fit_one_sided"),
              "目標", len(v["support"]), "有", m("support"), "近", m("support_near"), "財", m("funded"), "工", m("timed"))
    for k in ("main", "near_only", "one_sided"):
        print(k, json.dumps({a: b for a, b in out[k].items() if a != "y"}, ensure_ascii=False))
    print(out["ci"])


if __name__ == "__main__":
    main()
