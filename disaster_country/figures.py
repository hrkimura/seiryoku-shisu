"""output/results.json の値から記事の図を描く(計算はしない)。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
IMAGES = HERE.parent / "notes" / "images"
ACCENT, GRAY, INK, INK2 = "#2a78d6", "#c3c2b7", "#0b0b0b", "#52514e"
JA = {"Taiwan": "台湾", "Costa Rica": "コスタリカ", "Papua New Guinea": "パプアニューギニア", "El Salvador": "エルサルバドル",
      "Philippines": "フィリピン", "Japan": "日本", "Guatemala": "グアテマラ", "Chile": "チリ",
      "Trinidad and Tobago": "トリニダード・トバゴ", "Greece": "ギリシャ"}
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2})


def bars(labels, values, texts, colors, title, xlabel, path, height):
    fig, ax = plt.subplots(figsize=(8, height), dpi=180)
    y = range(len(values))[::-1]
    ax.barh(y, values, color=colors, height=0.62)
    for yi, v, t in zip(y, values, texts):
        ax.text(v + max(values) * 0.012, yi, t, va="center", fontsize=10.5)
    ax.set_yticks(list(y), labels, fontsize=10.5)
    ax.tick_params(axis="both", length=0)
    ax.set_xlim(0, max(values) * 1.13)
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.grid(axis="x", color="#e1e0d9", lw=0.7)
    ax.set_axisbelow(True)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main():
    r = json.loads((HERE / "output" / "results.json").read_text())
    q = r["quake_share"]
    v = [20.5, q["usgs_2000_2009"]["370"] * 100, 16.6, q["usgs_2011_2024"]["370"] * 100, q["usgs_1976_2025"]["370"] * 100]
    bars(["防災白書(2000〜2009年)", "USGSだけ(2000〜2009年)", "国交省の資料(2011〜2024年)", "USGSだけ(2011〜2024年)",
          "USGSだけ(1976〜2025年)"], v, [f"{x:.1f}%" for x in v], [GRAY, ACCENT, GRAY, ACCENT, ACCENT],
         "世界のM6以上の地震のうち、日本とその周辺の割合", "割合(%)", IMAGES / "disaster_quake_share.png", 3.2)
    top = r["quake_density"]["main"]["top"]
    bars([JA[n] for n, _ in top], [x for _, x in top], [f"{x:.2f}" for _, x in top],
         [ACCENT if n == "Japan" else GRAY for n, _ in top], "国土の平均的な地点で、100km以内に起きるM6以上の地震",
         "1年あたりの回数(1976〜2025年の平均)", IMAGES / "disaster_quake_density.png", 4.2)

    w, a, c = r["without_own_peak"], r["loss_all"], r["concentration"]["1980"]
    items = [("被害額の総額", a["usd"]), ("地震の多さ(国土の平均的な地点)", r["quake_density"]["main"]),
             ("被害額 ÷ GDP", a["pct_gdp"]), ("被害額 ÷ GDP(最悪の年を除く)", w["pct_gdp"]),
             ("死者が最悪の1年に集中する度合い", c["top1"]),
             ("死者 ÷ 人口", a["deaths_per_million"]), ("死者 ÷ 人口(最悪の年を除く)", w["deaths_per_million"]),
             ("死者 ÷ 人口(ふつうの年)", w["deaths_median_year"])]
    items.sort(key=lambda t: t[1]["rank"] / t[1]["n"])
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=180)
    for i, (_, s) in enumerate(items):
        y, x = len(items) - 1 - i, s["rank"] / s["n"] * 100
        ax.plot([0, 100], [y, y], color="#e1e0d9", lw=2, zorder=1)
        ax.plot(x, y, "o", ms=10, color=ACCENT, zorder=3)
        ax.text(x + 2.5, y + 0.14, f"{s['rank']}位 / {s['n']}", fontsize=10, va="bottom", zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
    ax.axvline(50, color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=2)
    ax.text(51, len(items) - 0.45, "真ん中", fontsize=9, color=INK2, va="center")
    ax.set_yticks(range(len(items))[::-1], [n for n, _ in items], fontsize=10.5)
    ax.set_xticks([0, 25, 50, 75, 100], ["最上位", "上位25%", "50%", "75%", "最下位"], fontsize=9.5)
    ax.set_xlim(-1, 101)
    ax.set_ylim(-0.5, len(items) - 0.2)
    ax.tick_params(length=0)
    ax.spines["bottom"].set_visible(False)
    fig.suptitle("物差しを変えたときの、日本の世界での位置", x=0.02, ha="left", fontsize=12.5)
    fig.tight_layout()
    fig.savefig(IMAGES / "disaster_rank.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
