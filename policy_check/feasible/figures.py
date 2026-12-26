"""記事の図。result.json と party_result.json の値を描くだけ。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.font_manager import fontManager  # noqa: E402

import cost_table  # noqa: E402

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

mean = json.loads((HERE / "party_result.json").read_text("utf-8"))["全部"]["mean"]
fig, ax = plt.subplots(figsize=(8.4, 4.8))
order = sorted(mean, key=mean.get, reverse=True)
for i, p in enumerate(order):
    v = sorted(r["ratio"] for r in speed if r["party"] == p)
    ax.plot([v[0], v[-1]], [i, i], color="#dddddd", lw=2, zorder=0)
    ax.scatter(v, [i] * len(v), s=62, color=[ORANGE if x > 1 else BLUE for x in v], alpha=0.75, edgecolor="white", zorder=2)
    ax.plot([mean[p]] * 2, [i - 0.3, i + 0.3], color="#191919", lw=2.5, zorder=3)
ax.set_yticks(range(len(order)), [f"{p}({sum(r['party'] == p for r in speed)}件)" for p in order])
axis(ax, 0.08)
ax.text(1.05, -0.75, "過去最高の速さ", color=GRAY, va="center")
ax.set_ylim(len(order) - 0.4, -1.1)
fig.tight_layout()
fig.savefig(OUT / "feasible_party.png", dpi=160, facecolor="white")

cells = cost_table.cells(cost_table.load())
owed = set(cost_table.on_debt(cost_table.load()))
place = json.loads((HERE / "party_map.json").read_text("utf-8"))
parties = sorted(place["財源"], key=lambda p: -place["財源"][p]["mean"])
LOOK = {"◎": ("#1c5cab", "white"), "○": ("#6da7ec", "#191919"), "△": ("#d5e6fa", "#191919"), "×": ("#9a9a9a", "white")}
fig, ax = plt.subplots(figsize=(8.4, 9.6))
y, topic = 0.0, None
for row, got in cells:
    if row["topic"] != topic:
        topic = row["topic"]
        y += 0.5 if y else 0
        ax.text(-8.6, y, topic, color=GRAY, fontsize=10.5, va="center")
        y += 0.9
    ax.text(-8.6, y, row["promise"], va="center", fontsize=11)
    ax.text(-0.75, y, row["cost"].replace("計算していない", "未計算").replace("(事業規模)", ""), va="center", ha="right", fontsize=10.5,
            color=GRAY if row["cost"] == "計算していない" else "#191919")
    for i, p in enumerate(parties):
        if p in got:
            back, ink = LOOK[got[p]]
            ax.add_patch(plt.Rectangle((i - 0.46, y - 0.42), 0.92, 0.84, color=back, lw=0))
            debt = (row["promise"], p) in owed
            ax.text(i - 0.2 * debt, y, got[p], color=ink, ha="center", va="center", fontsize=13)
            if debt:
                ax.text(i + 0.22, y, "借", color="white", ha="center", va="center", fontsize=9.5,
                        bbox={"boxstyle": "round,pad=0.12", "fc": "#c2410c", "ec": "none"})
        else:
            ax.plot(i, y, ".", color="#dddddd", ms=3)
    y += 1
for i, p in enumerate(parties):
    ax.text(i, -0.75, "\n".join(p) if len(p) == 3 else p, ha="center", va="bottom", fontsize=10.5, linespacing=1.0)
ax.text(-0.75, -0.75, "年の費用", ha="right", va="bottom", fontsize=10.5, color=GRAY)
for x, (m, t) in zip((-8.2, -4.2, -0.4, 4.6), (("◎", "費用の額と出所"), ("○", "出所だけ"), ("△", "党全体の方針だけ"), ("×", "見つからない"))):
    ax.add_patch(plt.Rectangle((x - 0.46, y + 0.38), 0.92, 0.84, color=LOOK[m][0], lw=0))
    ax.text(x, y + 0.8, m, color=LOOK[m][1], ha="center", va="center", fontsize=13)
    ax.text(x + 0.65, y + 0.8, t, va="center", fontsize=10.5)
ax.text(8.1, y + 0.8, "借", color="white", ha="center", va="center", fontsize=9.5, bbox={"boxstyle": "round,pad=0.12", "fc": "#c2410c", "ec": "none"})
ax.text(8.55, y + 0.8, "国債も使う", va="center", fontsize=10.5)
ax.set(xlim=(-8.8, len(parties) - 0.4), ylim=(y + 1.4, -2.6))
ax.axis("off")
fig.tight_layout()
fig.savefig(OUT / "feasible_money.png", dpi=160, facecolor="white")

both = [p for p in parties if p in place["速さ"]]
fig, ax = plt.subplots(figsize=(8.0, 8.0))
ax.axvline(0.5, color="#cccccc", lw=1, zorder=0)
ax.axhline(0.5, color="#cccccc", lw=1, zorder=0)
for p in both:
    a, b = place["速さ"][p], place["財源"][p]
    n = a["n"] + b["n"]
    ax.errorbar(a["mean"], b["mean"], xerr=a["half"], yerr=b["half"], color=BLUE, alpha=0.35, lw=1.3, zorder=1)
    ax.scatter(a["mean"], b["mean"], s=45 * n, color=BLUE, alpha=0.75, edgecolor="white", zorder=2)
    gap = 5 + (45 * n) ** 0.5 / 2
    side = p == "国民"
    ax.annotate(f"{p}({a['n']}・{b['n']})", (a["mean"], b["mean"]), xytext=(gap, 0) if side else (0, gap), textcoords="offset points",
                ha="left" if side else "center", va="center" if side else "bottom", zorder=3,
                bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.8})
for x, yy, t, h, v in ((0.01, 0.99, "財源の書き方は細かめ\n速さはゆるやか", "left", "top"), (0.99, 0.99, "財源の書き方は細かめ\n速さは急", "right", "top"),
                       (0.01, 0.01, "財源の書き方は薄め\n速さはゆるやか", "left", "bottom"), (0.99, 0.01, "財源の書き方は薄め\n速さは急", "right", "bottom")):
    ax.text(x, yy, t, ha=h, va=v, color=GRAY, fontsize=10.5)
ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xticks=[], yticks=[], xlabel="必要な速さ(右ほど、過去の記録に比べて急)", ylabel="財源の書き方(上ほど細かい。まかなえるかどうかではない)")
ax.spines[:].set_color("#cccccc")
fig.tight_layout()
fig.savefig(OUT / "feasible_map.png", dpi=160, facecolor="white")
