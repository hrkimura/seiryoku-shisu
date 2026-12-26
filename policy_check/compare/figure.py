"""result.json の値を図にする。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties, fontManager  # noqa: E402

from prepare import HERE  # noqa: E402

INK, SUB, BLUE, ORANGE = "#191919", "#666666", "#257de0", "#f47230"
for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
    fontManager.addfont(p)
    plt.rcParams["font.family"] = FontProperties(fname=p).get_name()
plt.rcParams.update({"text.color": INK, "axes.labelcolor": SUB, "xtick.color": SUB, "ytick.color": INK, "font.size": 11})

r = json.loads((HERE / "result.json").read_text("utf-8"))
d, ci, m = r["party"], r["ci"], r["main"]


def base(ax, names, title):
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=12, color=INK, pad=10)
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)


fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), constrained_layout=True)
names = [p for p in sorted(d, key=lambda p: -sum(d[p]["fit"]) / max(1, len(d[p]["fit"]))) if len(d[p]["fit"]) >= 5]
ax = axes[0]
base(ax, [f"{p}({sum(d[p]['fit'])}/{len(d[p]['fit'])})" for p in names], "統計と合った割合(判定できた事実の主張)")
for i, p in enumerate(names):
    ax.plot([100 * v for v in ci["fit"][p]], [i, i], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot(100 * sum(d[p]["fit"]) / len(d[p]["fit"]), i, "o", ms=9, color=BLUE, mec="white", mew=1.5)
ax.set_xlim(0, 103)
ax.set_xlabel("% 線は90%区間")
names = sorted((p for p in d if len(d[p]["support"]) >= 5), key=lambda p: -sum(d[p]["support"]) / len(d[p]["support"]))
ax = axes[1]
base(ax, [f"{p}({sum(d[p]['support'])}/{len(d[p]['support'])})" for p in names], "財源か工程が書かれた割合(数字の目標)")
for i, p in enumerate(names):
    ax.plot([100 * v for v in ci["support"][p]], [i, i], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
    ax.plot(100 * sum(d[p]["support_near"]) / len(d[p]["support_near"]), i, "D", ms=8, color=ORANGE, mec="white", mew=1.5,
            zorder=3, label="目標の前後400字だけで判定" if i == 0 else None)
    ax.plot(100 * sum(d[p]["support"]) / len(d[p]["support"]), i, "o", ms=9, color=BLUE, mec="white", mew=1.5,
            zorder=4, label="文書の財源の説明も含めて判定" if i == 0 else None)
ax.set_xlim(-3, 103)
ax.set_xlabel("% 線は文書全体で判定したときの90%区間")
ax.legend(loc="lower right", frameon=False, fontsize=10)
fig.savefig(HERE / "fig_indicators.png", dpi=160, facecolor="white")

order = sorted(range(len(m["party"])), key=lambda i: (m["boot"][i][1], m["party"][i]))
fig, ax = plt.subplots(figsize=(7.5, 4.6), constrained_layout=True)
base(ax, [m["party"][i] for i in order], "3つの指標をまとめた順位の動く幅(標本と重みを引き直した2,000回)")
for y, i in enumerate(order):
    lo, mid, hi = m["boot"][i]
    ax.plot([lo, hi], [y, y], color=BLUE, lw=2, solid_capstyle="round")
    ax.plot(mid, y, "o", ms=9, color=BLUE, mec="white", mew=1.5)
n = len(order)
ax.set_xlim(0.7, n + 0.3)
ax.set_xticks(range(1, n + 1))
ax.set_xlabel("順位 点は中央値、線は90%区間")
fig.savefig(HERE / "fig_ranks.png", dpi=160, facecolor="white")
