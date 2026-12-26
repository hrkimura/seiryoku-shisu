"""記事(notes/policy00_compare_draft.md)の図。result.json の値を描くだけ。"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import fontManager  # noqa: E402

from prepare import HERE  # noqa: E402

OUT = HERE.parents[1] / "notes" / "images"
fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 12, "text.color": "#191919",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#191919"})
BLUE, ORANGE = "#257de0", "#f47230"
r = json.loads((HERE / "result.json").read_text("utf-8"))
d, ci = r["party"], r["ci"]


def draw(key, unit, name, near=None):
    names = sorted((p for p in d if len(d[p][key]) >= 5), key=lambda p: -sum(d[p][key]) / len(d[p][key]))
    fig, ax = plt.subplots(figsize=(8.4, 0.42 * len(names) + 1.5))
    for i, p in enumerate(names):
        ax.plot([100 * v for v in ci[key][p]], [i, i], color=BLUE, lw=2.2, solid_capstyle="round", zorder=2)
        if near:
            ax.plot(100 * sum(d[p][near]) / len(d[p][near]), i, "D", ms=8, color=ORANGE, mec="white", mew=1.5, zorder=3,
                    label="目標のすぐ近く(前後400字)だけで判定" if i == 0 else None)
        ax.plot(100 * sum(d[p][key]) / len(d[p][key]), i, "o", ms=10, color=BLUE, mec="white", mew=1.5, zorder=4,
                label="離れた場所の財源の説明も含めて判定" if near and i == 0 else None)
    ax.set_yticks(range(len(names)), [f"{p}({sum(d[p][key])}/{len(d[p][key])}{unit})" for p in names])
    ax.set(xlim=(-2, 102), ylim=(len(names) - 0.4, -0.6), xticks=range(0, 101, 20))
    ax.set_xlabel("割合(%)")
    ax.grid(axis="x", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    if near:
        ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1), ncol=2, frameon=False, fontsize=10.5, handletextpad=0.3)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160, facecolor="white")


draw("fit", "件", "compare_facts.png")
draw("support", "件", "compare_goals.png", near="support_near")
