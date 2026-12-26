"""記事の図。result.json の値を描くだけ。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import fontManager  # noqa: E402

HERE = Path(__file__).resolve().parent
fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 12, "text.color": "#191919"})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
rows = sorted(json.loads((HERE / "result.json").read_text("utf-8"))["speed"], key=lambda r: -r["ratio"])
fig, ax = plt.subplots(figsize=(8.4, 6.0))
for i, r in enumerate(rows):
    ax.barh(i, r["ratio"], height=0.62, color=ORANGE if r["ratio"] > 1 else BLUE)
    ax.text(r["ratio"] + 0.05 if r["ratio"] > 1 else 1.05, i, f"{r['ratio']:.1f}倍", va="center")
ax.axvline(1, color=GRAY, lw=1, ls=(0, (4, 3)))
ax.text(1.03, -0.85, "過去最高の速さ", color=GRAY, va="center")
ax.set_yticks(range(len(rows)), [r["party"] + (":\n" if len(r["party"]) > 15 else ": ") + f"{r['topic']} {r['goal']}" for r in rows])
ax.set(ylim=(len(rows) - 0.4, -1.2), xlim=(0, 4.9), xticks=[])
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(HERE.parents[1] / "notes" / "images" / "feasible_speed.png", dpi=160, facecolor="white")
