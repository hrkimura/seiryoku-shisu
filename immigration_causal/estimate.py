"""固定効果つきの最小二乗と二段階最小二乗。標準誤差は群(都道府県)で頑健、小標本の補正つき。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fit:
    coef: float
    se: float
    n: int
    first_stage_f: float = float("nan")

    @property
    def ci(self) -> tuple[float, float]:
        return (self.coef - 1.96 * self.se, self.coef + 1.96 * self.se)


def fe_design(t: pd.DataFrame, controls: list[str], fe: list[str]) -> np.ndarray:
    parts = [np.ones((len(t), 1)), t[controls].to_numpy(float).reshape(len(t), -1)]
    for f in fe:
        parts.append(pd.get_dummies(t[f], drop_first=True, dtype=float).to_numpy())
    return np.column_stack(parts)


def cluster_vcov(x, u, w, groups, bread) -> np.ndarray:
    meat = np.zeros((x.shape[1], x.shape[1]))
    for g in np.unique(groups):
        idx = groups == g
        s = (x[idx] * (w[idx] * u[idx])[:, None]).sum(axis=0)
        meat += np.outer(s, s)
    n, k, g = len(u), np.linalg.matrix_rank(x), len(np.unique(groups))
    c = g / (g - 1) * (n - 1) / (n - k)
    return c * bread @ meat @ bread


def _wls(y, x, w, groups):
    xw = x * w[:, None]
    bread = np.linalg.pinv(x.T @ xw)
    b = bread @ (xw.T @ y)
    return b, cluster_vcov(x, y - x @ b, w, groups, bread)


def _prep(t, cols, weight):
    t = t.dropna(subset=[c for c in cols if c]).reset_index(drop=True)
    w = np.ones(len(t)) if weight is None else t[weight].to_numpy(float)
    return t, w


def ols(t: pd.DataFrame, y: str, d: str, controls=(), fe=("pref", "year"), weight=None, cluster="pref") -> Fit:
    controls, fe = list(controls), list(fe)
    t, w = _prep(t, [y, d, weight] + controls, weight)
    x = np.column_stack([t[d].to_numpy(float), fe_design(t, controls, fe)])
    b, v = _wls(t[y].to_numpy(float), x, w, t[cluster].to_numpy())
    return Fit(float(b[0]), float(np.sqrt(v[0, 0])), len(t))


def tsls(t: pd.DataFrame, y: str, d: str, z: str, controls=(), fe=("pref", "year"), weight=None,
         cluster="pref") -> Fit:
    controls, fe = list(controls), list(fe)
    t, w = _prep(t, [y, d, z, weight] + controls, weight)
    g = t[cluster].to_numpy()
    xc = fe_design(t, controls, fe)
    zx = np.column_stack([t[z].to_numpy(float), xc])
    dv = t[d].to_numpy(float)
    pi, vpi = _wls(dv, zx, w, g)
    f = float(pi[0] ** 2 / vpi[0, 0])
    xhat = np.column_stack([zx @ pi, xc])
    xw = xhat * w[:, None]
    bread = np.linalg.pinv(xhat.T @ xw)
    yv = t[y].to_numpy(float)
    b = bread @ (xw.T @ yv)
    u = yv - np.column_stack([dv, xc]) @ b
    v = cluster_vcov(xhat, u, w, g, bread)
    return Fit(float(b[0]), float(np.sqrt(v[0, 0])), len(t), f)
