"""個人の単位: 住む県の犯罪の増え方と、外国人への見方・治安の重視・参政党への投票(PLAN.md、探索)。

東大谷口研・朝日2026年有権者調査の個票(再配布不可、sanseito_profile/data/utas)。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import crime
import sanseito_crime as sc

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output"
sys.path.insert(0, str(ROOT.parent / "sanseito_profile"))
import profile_utas as pu  # noqa: E402

THREAT = {4, 5}        # Q36_6: 4「どちらかと言えばB(文化や伝統が脅かされる)」5「Bに近い」
MISSING = 99


def individuals(df: pd.DataFrame, pref: pd.DataFrame) -> pd.DataFrame:
    """回答者に、住む県の犯罪の指標(標準化)を付ける。無回答は欠損にする。"""
    d = pd.DataFrame({
        "sanseito": df["sanseito"],
        "threat": df["Q36_6"].map(lambda v: np.nan if v == MISSING else float(v in THREAT)),
        "security": df["Q35_9"].map(lambda v: np.nan if v == MISSING else float(v in pu.AGREE)),
        "age_g": df["age_g"], "male": df["male"], "pref": df["Prefecture"],
    })
    z = pref.set_index("pref")[["d_crime", "farrest"]]
    z = (z - z.mean()) / z.std()
    return d.join(z, on="pref")


def logit(d: pd.DataFrame, y: str, x: str) -> dict:
    t = d.dropna(subset=[y, x, "age_g", "male"])
    fit = smf.logit(f"{y} ~ {x} + C(age_g) + male", data=t).fit(disp=0, cov_type="cluster",
                                                                  cov_kwds={"groups": t["pref"]})
    b, se = fit.params[x], fit.bse[x]
    return {"y": y, "x": x, "or": np.exp(b), "lo": np.exp(b - 1.96 * se), "hi": np.exp(b + 1.96 * se),
            "p": float(fit.pvalues[x]), "n": int(fit.nobs), "mean_y": t[y].mean()}


def run(d: pd.DataFrame) -> pd.DataFrame:
    rows = [logit(d, y, x) for x in ("d_crime", "farrest") for y in ("sanseito", "threat", "security")]
    rows += [logit(d, "sanseito", x) for x in ("threat", "security")]
    return pd.DataFrame(rows)


LABELS = [
    ("sanseito", "threat", "外国人を脅威とみる → 参政党に投票"),
    ("sanseito", "security", "治安のための権利制約に賛成 → 参政党に投票"),
    ("sanseito", "d_crime", "住む県の犯罪の増え方 → 参政党に投票"),
    ("threat", "d_crime", "住む県の犯罪の増え方 → 外国人を脅威とみる"),
    ("sanseito", "farrest", "住む県の外国人の検挙 → 参政党に投票"),
    ("threat", "farrest", "住む県の外国人の検挙 → 外国人を脅威とみる"),
]


def figure(r: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import importlib.util
    import matplotlib.ticker
    import matplotlib.pyplot as plt
    # sanseito_profile にも figures.py があり、検索パスの先頭に入れているので、こちらのものを場所で読む
    spec = importlib.util.spec_from_file_location("ic_figures", ROOT / "figures.py")
    figures = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(figures)
    figures._style()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ys = np.arange(len(LABELS))[::-1]
    for yv, (y, x, lab) in zip(ys, LABELS):
        row = r[(r["y"] == y) & (r["x"] == x)].iloc[0]
        c = figures.S1 if x in ("threat", "security") else figures.S2
        ax.plot([row.lo, row.hi], [yv, yv], color=c, lw=2, solid_capstyle="round")
        ax.plot(row["or"], yv, "o", color=c, ms=8, mec=figures.BG, mew=2)
    ax.axvline(1, color=figures.INK2, lw=1)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_yticks(ys, [lab for *_, lab in LABELS])
    ax.grid(axis="x", color=figures.GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("オッズ比(1より右なら、そうである人ほど多い)。点=推定、線=95%区間")
    fig.tight_layout()
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    panel = pd.read_csv(OUT / "crime_panel.csv")
    pref = sc.pref_crime(panel, crime.foreign_arrests())
    d = individuals(pu.load(), pref)
    r = run(d)
    r.to_csv(OUT / "utas_crime.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"回答者 {len(d)}、参政党 {int(d['sanseito'].sum())}", file=sys.stderr)
    print(r.round(3).to_string(index=False), file=sys.stderr)
    figure(r, OUT / "figs" / "fig_utas_crime.png")
