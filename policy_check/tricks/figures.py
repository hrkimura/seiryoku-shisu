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
VERDICTS = {"ひっくり返る": ORANGE, "弱まる": "#fbd0b5", "変わらない": "#d3dae1", "確かめられない": "#8a949e"}
party = json.loads((HERE / "result.json").read_text("utf-8"))["party"]
rows = sorted(party, key=lambda p: -sum(party[p].values()))
party["全体"] = {k: sum(party[p][k] for p in rows) for k in VERDICTS}
pos = {p: i for i, p in enumerate(rows)} | {"全体": len(rows) + 0.5}
fig, ax = plt.subplots(figsize=(8.4, 5.4))
for p, y in pos.items():
    pct, left = shares(party[p], LEAST), 0
    ax.text(101.5, y, f"{sum(party[p].values())}件", va="center", color=GRAY)
    if pct is None:
        ax.text(0.5, y, "、".join(f"{k}{v}件" for k, v in party[p].items() if v), va="center", color=GRAY)
        continue
    for k, color in VERDICTS.items():
        ax.barh(y, pct[k], left=left, height=0.66, color=color, edgecolor="white", linewidth=1.5)
        if pct[k] >= 6:
            ax.text(left + pct[k] / 2, y, f"{pct[k]:.0f}%", ha="center", va="center", color="#191919", fontsize=11)
        left += pct[k]
ax.set(xlim=(0, 110), ylim=(pos["全体"] + 0.5, -0.6), xticks=[])
ax.set_yticks(list(pos.values()), list(pos))
ax.tick_params(axis="y", colors="#191919")
ax.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in VERDICTS.values()], list(VERDICTS), loc="lower left",
          bbox_to_anchor=(-0.01, 1), ncol=4, frameon=False, handlelength=0.9, handletextpad=0.4, borderaxespad=0.2)
clean(ax)
fig.tight_layout()
fig.savefig(OUT / "tricks_party.png", dpi=160, facecolor="white")
