"""記事(notes/policy00_compare_draft.md)の図。tax_revenue.csv と公表値を描くだけ。"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import fontManager  # noqa: E402

from tally import shares  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "notes" / "images"
fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 12, "text.color": "#191919",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"


def clean(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


tax = {int(r["year"]): float(r["income"]) + float(r["corporate"]) for r in csv.DictReader(open(HERE / "tax_revenue.csv"))}
fig, ax = plt.subplots(figsize=(8.4, 4.3))
real = {int(k): v for k, v in json.loads((HERE / "result.json").read_text("utf-8"))["tax_real"].items()}
ax.plot(list(real), list(real.values()), color="#9aa5b1", lw=2, zorder=1.5)
ax.axhline(tax[2023], color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
ax.plot(list(tax), list(tax.values()), color=BLUE, lw=2.2, zorder=2)
for y, c in ((1990, ORANGE), (2000, BLUE), (2023, BLUE)):
    ax.plot(y, tax[y], "o", ms=9, color=c, mec="white", mew=1.5, zorder=3)
ax.annotate(f"1990年度 {tax[1990]:.1f}兆円\n(公約の起点)", (1990, tax[1990]), (1990, 28.6), ha="center", va="center")
ax.text(1993.6, 42.6, "物価の上昇を除いた額(2023年度の価格)", color="#5f6b77")
ax.text(2010.4, 18.6, "金額のまま", color=BLUE)
ax.annotate(f"2000年度 {tax[2000]:.1f}兆円", (2000, tax[2000]), (2000.6, 36), ha="left", va="center")
ax.annotate(f"2023年度\n{tax[2023]:.1f}兆円", (2023, tax[2023]), (2022.4, 43), ha="center", va="center")
ax.set(xlim=(1986, 2025), ylim=(0, 56), xticks=range(1990, 2024, 5), ylabel="所得税と法人税の合計(兆円)")
ax.set_xticks([1987, 1990, 1995, 2000, 2005, 2010, 2015, 2020, 2023])
ax.grid(axis="y", color="#e6e6e6", lw=0.8)
clean(ax)
fig.tight_layout()
fig.savefig(OUT / "tricks_tax.png", dpi=160, facecolor="white")

fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.6), sharex=True)
for ax, title, edu, dfn in ((axes[0], "国の予算だけ(2025年度)", 4.2, 8.7), (axes[1], "国と地方を合わせる(2023年度)", 18.5, 8.0)):
    ax.barh([0, 1], [edu, dfn], height=0.55, color=[BLUE, ORANGE])
    for i, v in enumerate((edu, dfn)):
        ax.text(v + 0.4, i, f"{v}兆円", va="center")
    ax.set_yticks([0, 1], ["教育", "防衛"])
    ax.tick_params(axis="y", colors="#191919")
    ax.set(ylim=(1.6, -0.6), xlim=(0, 23), xticks=[])
    ax.set_title(title, fontsize=12.5, loc="left")
    clean(ax)
fig.tight_layout(w_pad=3)
fig.savefig(OUT / "tricks_defence.png", dpi=160, facecolor="white")

LEAST = 5
result = json.loads((HERE / "result.json").read_text("utf-8"))
kinds = {p: {"現状": k["F"], "約束": k["G"]} for p, k in result["kinds"].items()}
order = sorted(kinds, key=lambda p: -kinds[p]["現状"] / sum(kinds[p].values()))
verdicts = {p: result["party"].get(p, {}) for p in order}


def total(groups):
    return {k: sum(g.get(k, 0) for g in groups.values()) for k in next(iter(groups.values()))}


kinds["全体"], verdicts["全体"] = total(kinds), total(verdicts)
rows = [*order, "全体"]
pos = {p: i + (0.5 if p == "全体" else 0) for i, p in enumerate(rows)}
fig, axes = plt.subplots(1, 2, figsize=(9.6, 6.2), sharey=True)
panels = (("現状の数字と約束の数字", kinds, {"現状": (BLUE, "white"), "約束": ("#d3dae1", "#191919")}),
          ("つついた結果", verdicts, {"ひっくり返る": (ORANGE, "#191919"), "弱まる": ("#fbd0b5", "#191919"),
                                  "変わらない": ("#d3dae1", "#191919"), "確かめられない": ("#8a949e", "#191919")}))
for ax, (title, groups, colors) in zip(axes, panels):
    for p in rows:
        n, pct, left = sum(groups[p].values()), shares(groups[p], LEAST), 0
        ax.text(103, pos[p], f"{n}件", va="center", color=GRAY, fontsize=11)
        if pct is None:
            names = "、".join(f"{k}{v}件" for k, v in groups[p].items() if v)
            ax.text(1, pos[p], names or "なし", va="center", color=GRAY, fontsize=11)
            continue
        for k, (color, ink) in colors.items():
            ax.barh(pos[p], pct[k], left=left, height=0.66, color=color, edgecolor="white", linewidth=1.5)
            if pct[k] >= 6:
                ax.text(left + pct[k] / 2, pos[p], f"{pct[k]:.0f}%", ha="center", va="center", color=ink, fontsize=10)
            left += pct[k]
    ax.set(xlim=(0, 118), ylim=(pos["全体"] + 0.5, -0.6), xticks=[])
    ax.set_yticks(list(pos.values()), rows)
    ax.tick_params(axis="y", colors="#191919")
    ax.set_title(title, fontsize=13, loc="left", pad=34)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c, _ in colors.values()], list(colors), loc="lower left",
              bbox_to_anchor=(-0.01, 0.995), ncol=4, frameon=False, fontsize=10.5, handlelength=0.9,
              handletextpad=0.4, columnspacing=0.9, borderaxespad=0.2)
    clean(ax)
fig.tight_layout(w_pad=2)
fig.savefig(OUT / "tricks_party.png", dpi=160, facecolor="white")
