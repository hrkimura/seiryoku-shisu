"""結果の図: 外国人の割合が1ポイント上がったときの変化(%、操作変数、95%区間)。"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from crime_analysis import OUT  # noqa: E402

S1, S2, INK, INK2, GRID, BG = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def _style():
    if any("Noto Sans CJK JP" in f.name for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK, "figure.facecolor": BG, "axes.facecolor": BG})


def _pct(b):
    return 100 * (np.exp(b) - 1)


def crime_rows():
    main = pd.read_csv(OUT / "crime_results.csv")
    rob = pd.read_csv(OUT / "crime_robust.csv")
    lab = {"total": "刑法犯全体", "theft": "窃盗", "nontheft": "窃盗以外"}
    rows = []
    for k, name in lab.items():
        a = main[(main.spec == "主(割合1pt)") & (main.outcome == k) & (main.method == "操作変数")].iloc[0]
        b = rob[(rob.spec == "初期の犯罪率×年(割合1pt)") & (rob.outcome == k) & (rob.method == "操作変数")].iloc[0]
        rows.append((name, a, b))
    return rows


def econ_rows():
    r = pd.read_csv(OUT / "economy_results.csv")
    rows = []
    for name in ["1人あたり実質県内総生産", "就業者1人あたり実質県内総生産", "雇用者1人あたり雇用者報酬", "実質県内総生産(規模)"]:
        a = r[(r.outcome == name) & (r.spec == "統制なし") & (r.method == "操作変数")].iloc[0]
        b = r[(r.outcome == name) & (r.spec == "主(初期値×年度)") & (r.method == "操作変数")].iloc[0]
        rows.append((name, a, b))
    return rows


def panel(ax, rows, title, labels, legend_loc="lower right"):
    y = np.arange(len(rows))[::-1]
    for i, (name, a, b) in enumerate(rows):
        for off, r, c, m, lab in ((0.14, a, S1, "o", labels[0]), (-0.14, b, S2, "s", labels[1])):
            ax.plot([_pct(r.lo), _pct(r.hi)], [y[i] + off] * 2, color=c, lw=2, solid_capstyle="round")
            ax.plot(_pct(r.coef), y[i] + off, m, color=c, ms=8, mec=BG, mew=2, label=lab if i == 0 else None)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc=legend_loc)


def main():
    _style()
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 6.4), gridspec_kw={"height_ratios": [3, 4]})
    panel(axes[0], crime_rows(), "治安(都道府県×年、2014〜2025年)", ["県・年の固定効果のみ(事前の計画)", "+2014年の犯罪率×年"])
    panel(axes[1], econ_rows(), "経済(都道府県×年度、2014〜2023年度)", ["県・年度の固定効果のみ", "+2014年度の値×年度(事前の計画)"], "upper right")
    axes[1].set_xlim(-10.5, 22)
    axes[1].set_xlabel("外国人の割合が1ポイント上がったときの変化(%)。点=操作変数の推定、線=95%区間")
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "fig_effects.png", dpi=200)


if __name__ == "__main__":
    main()
