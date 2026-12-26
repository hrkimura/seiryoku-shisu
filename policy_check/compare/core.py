"""全党の比較に使う計算(基準は RULES.md)。"""
from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
from scipy.optimize import linprog

MULTI = "FGE"
SINGLE = "XU"


def valid_label(s: str) -> bool:
    return s in SINGLE and len(s) == 1 or bool(s) and s == "".join(c for c in MULTI if c in s)


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return math.nan if pe == 1 else (po - pe) / (1 - pe)


def agreement(a: dict[str, str], b: dict[str, str]) -> dict[str, float]:
    if set(a) != set(b):
        raise ValueError("2回の分類の対象が違う")
    keys = sorted(a)
    out = {"n": len(keys), "exact": sum(a[k] == b[k] for k in keys) / len(keys)}
    for c in MULTI + SINGLE:
        out[c] = kappa([c in a[k] for k in keys], [c in b[k] for k in keys])
    return out


def step(value: str) -> Decimal:
    """書かれた一番下の0でない桁の大きさ。0でない数字が先頭の1だけなら1桁細かくする。"""
    d = Decimal(value)
    if d == 0:
        raise ValueError("0 は桁を決められない")
    if "." in value:
        return Decimal(1).scaleb(d.as_tuple().exponent)
    digits = value.lstrip("-")
    zeros = len(digits) - len(digits.rstrip("0"))
    if digits.rstrip("0") == "1" and zeros:
        zeros -= 1
    return Decimal(10) ** zeros


def top_step(value: str) -> Decimal:
    return Decimal(10) ** Decimal(value).adjusted()


def accepted(value: str, kind: str = "") -> tuple[float, float]:
    """統計の値が入れば「合う」とする範囲。kind は "" / over(超・以上) / under(弱・近く・未満)。"""
    d = Decimal(value)
    if kind == "over":
        return float(d), float(d + top_step(value))
    if kind == "under":
        return float(d - top_step(value)), float(d)
    if kind:
        raise ValueError(kind)
    h = step(value) / 2
    return float(d - h), float(d + h)


def verdict(value: str, kind: str, stat: float) -> tuple[str, float]:
    lo, hi = accepted(value, kind)
    err = abs(float(value) - stat) / abs(stat)
    eps = 1e-9 * max(1.0, abs(hi))
    return ("合う" if lo - eps <= stat <= hi + eps else "合わない"), err


def bod(y: np.ndarray) -> np.ndarray:
    """Benefit of the Doubt。行が党、列が指標。"""
    n, m = y.shape
    out = np.empty(n)
    for i in range(n):
        r = linprog(-y[i], A_ub=y, b_ub=np.ones(n), bounds=[(0, None)] * m)
        if not r.success:
            raise RuntimeError(r.message)
        out[i] = -r.fun
    return out


def dominated(y: np.ndarray) -> list[list[int]]:
    return [[j for j in range(len(y)) if np.all(y[j] >= y[i]) and np.any(y[j] > y[i])] for i in range(len(y))]


def ranks(score: np.ndarray) -> np.ndarray:
    """大きいほど1位。同点は平均の順位。"""
    s = np.asarray(score)[..., None, :]
    v = np.asarray(score)[..., :, None]
    return (s > v).sum(-1) + ((s == v).sum(-1) + 1) / 2


def smaa(y: np.ndarray, rng: np.random.Generator, draws: int = 10_000) -> np.ndarray:
    w = rng.dirichlet(np.ones(y.shape[1]), draws)
    return ranks(w @ y.T)


def indicators(errors, fits, supported) -> tuple[float, float, float]:
    return 1 - min(float(np.median(errors)), 1.0), float(np.mean(fits)), float(np.mean(supported))


def bootstrap_ranks(data: list[tuple[np.ndarray, np.ndarray, np.ndarray]], rng: np.random.Generator,
                    draws: int = 2_000) -> np.ndarray:
    out = np.empty((draws, len(data)))
    for b in range(draws):
        y = []
        for e, f, g in data:
            i, j = rng.integers(len(e), size=len(e)), rng.integers(len(g), size=len(g))
            y.append(indicators(e[i], f[i], g[j]))
        out[b] = smaa(np.array(y), rng, 1)[0]
    return out


def stable(rank_draws: np.ndarray) -> bool:
    lo, hi = np.quantile(rank_draws, [0.05, 0.95], axis=0)
    return bool(np.sum(hi - lo <= 2) > rank_draws.shape[1] / 2)
