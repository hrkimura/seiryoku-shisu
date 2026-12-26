"""記事の図。result.json、party_map.json、burden.json の値を描くだけ。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.font_manager import fontManager  # noqa: E402

import party_map  # noqa: E402

HERE = Path(__file__).resolve().parent
fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 12, "text.color": "#191919"})
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#666666"
TICKS = [0.1, 0.3, 1, 3, 10, 30]
OUT = HERE.parents[1] / "notes" / "images"


def axis(ax, low):
    ax.set_xscale("log")
    ax.axvline(1, color=GRAY, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_xticks(TICKS, [f"{t:g}倍" for t in TICKS], color=GRAY)
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlim(low, 75)


speed = json.loads((HERE / "result.json").read_text("utf-8"))["speed"]
merged = {}
for r in speed:
    merged.setdefault((r["topic"], r["goal"], r["ratio"]), []).append(r["party"])
rows = sorted(merged.items(), key=lambda x: -x[0][2])
fig, ax = plt.subplots(figsize=(8.4, 12.8))
for i, ((_, _, v), _) in enumerate(rows):
    ax.barh(i, v - 1, left=1, height=0.62, color=ORANGE if v > 1 else BLUE)
    ax.text(v * 1.08 if v > 1 else v / 1.08, i, f"{v:.0f}倍" if v >= 10 else f"{v:.1f}倍" if v >= 0.95 else f"{v:.2f}倍", va="center", ha="left" if v > 1 else "right")
ax.set_yticks(range(len(rows)), ["・".join(p) + (":\n" if len(p) > 3 else ": ") + f"{t.replace('自民の', '党の')} {g}" for (t, g, _), p in rows], fontsize=11, linespacing=1.0)
axis(ax, 0.035)
ax.text(1.05, -1.0, "過去最高の速さ", color=GRAY, va="center")
ax.set_ylim(len(rows) - 0.4, -1.5)
fig.tight_layout()
fig.savefig(OUT / "feasible_speed.png", dpi=160, facecolor="white")

place = json.loads((HERE / "party_map.json").read_text("utf-8"))
pay = json.loads((HERE / "burden.json").read_text("utf-8"))
fig, ax = plt.subplots(figsize=(8.0, 8.0))
ax.axvline(0.5, color="#cccccc", lw=1, zorder=0)
for v, t in ((pay["growth"], "成長だけで吸収できる(約{:.0f}兆円)"), (pay["two_percent"], "物価も毎年2%上がれば吸収できる(約{:.0f}兆円)")):
    ax.axhline(v, color="#c2410c", lw=1, ls=(0, (5, 3)), zorder=0)
    ax.text(0.01, v + 0.4, t.format(v), color="#c2410c", fontsize=10, va="bottom")
SPOT = {"自民": (0, 9, "center"), "公明": (-4, -14, "right"), "みらい": (9, 5, "left"), "国民": (-10, 6, "right"),
        "立憲": (-7, -13, "right"), "維新": (9, 5, "left"), "れいわ": (0, 9, "center"), "共産": (9, 6, "left"), "参政": (-9, 6, "right")}
for p, (dx, dy, ha) in SPOT.items():
    x, v = place["速さ"][p], pay["parties"][p]
    ax.errorbar(x["mean"], v["left"], xerr=party_map.pair_half(x), color=BLUE, alpha=0.3, lw=1.3, zorder=1)
    ax.plot([x["mean"]] * 2, [v["left"], v["cost"]], color=BLUE, alpha=0.75, lw=3, zorder=1)
    ax.scatter(x["mean"], v["left"], s=110, color=BLUE, edgecolor="white", zorder=2, clip_on=False)
    ax.annotate(p, (x["mean"], v["left"]), xytext=(dx, dy), textcoords="offset points", ha=ha, va="bottom" if dy > 0 else "center", zorder=3)
ax.set(xlim=(0, 1), ylim=(-3, 72), xticks=[], xlabel="ゆるやか  ←  過去の記録に比べた、必要な速さ  →  急", ylabel="書かれた財源では足りない額(年、兆円)")
ax.text(0.01, 69.5, "太い縦線: 書かれた財源をまったく信じない場合まで\n縦線のない党: 額の書かれた財源がない\n細い横線: 重ならない2党は、速さに差がある", color=GRAY, fontsize=10, va="top")
ax.spines[:].set_color("#cccccc")
fig.tight_layout()
fig.savefig(OUT / "feasible_map.png", dpi=160, facecolor="white")
