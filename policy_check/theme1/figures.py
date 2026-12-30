"""テーマ1の記事の図。results.json の値を描くだけ。"""
import csv
import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
OUT = HERE.parents[1] / "notes" / "images"
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 12, "axes.edgecolor": "#c2c2c2",
                     "text.color": "#191919", "xtick.color": "#666666", "ytick.color": "#191919"})
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
r = json.loads((HERE / "results.json").read_text())


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=0)


def burden():
    t = r["take_home"]
    rows = [("国民負担率(2026年度の見通し)\n国民所得に対する税と保険料の全体", r["burden"]["2026"]["rate"], GRAY),
            ("働く世帯の負担、広い数え方\n会社負担の保険料と消費税も含む", (1 - t["wide"]) * 100, BLUE),
            ("働く世帯の負担\n直接税と社会保険料など", (1 - t["narrow"]) * 100, BLUE)]
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    for i, (_, v, c) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.5)
        ax.text(36 if 32 < v < 35 else v + 0.8, i, f"{v:.1f}%", va="center")
    ax.axvline(35, color="#191919", lw=1.2, ls="--")
    ax.text(35.4, -0.62, "参政党の目標 35%", va="center", fontsize=11)
    ax.set_yticks(range(3), [x[0] for x in rows], fontsize=11)
    ax.set(xlim=(0, 56), ylim=(2.5, -0.85), xticks=range(0, 51, 10))
    ax.set_xlabel("負担の割合(%)", color="#666666")
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "tax_burden.png", dpi=160)


def takehome():
    t = r["take_home"]
    rows = [("公約のいう\n今の手取り", 50, GRAY, "およそ半分"),
            ("実際の手取り\n(税と社会保険料の後)", t["narrow"] * 100, BLUE, None),
            ("会社負担の保険料と\n消費税も引いた場合", t["wide"] * 100, BLUE, None)]
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    for i, (_, v, c, label) in enumerate(rows):
        ax.barh(i, v, color=c, height=0.5)
        ax.text(max(v, 200 / 3) + 1.2 if label is None else v + 1.2, i, label or f"{v:.0f}%", va="center")
    ax.axvline(200 / 3, color="#191919", lw=1.2, ls="--")
    ax.text(200 / 3 + 0.8, -0.62, "参政党の目標 3分の2", va="center", fontsize=11)
    ax.set_yticks(range(3), [x[0] for x in rows], fontsize=11)
    ax.set(xlim=(0, 100), ylim=(2.5, -0.85), xticks=range(0, 101, 20))
    ax.set_xlabel("収入に占める手取りの割合(%)", color="#666666")
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "tax_takehome.png", dpi=160)


def package():
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    x = 0
    for name, v, c in (("消費税の廃止", r["vat"], BLUE), ("保険料の半減", r["ssc_half"], ORANGE),
                       ("子どもへの給付", r["child"], AQUA)):
        ax.barh(0, v, left=x, color=c, height=0.5, edgecolor="white", linewidth=2)
        ax.text(x + v / 2, 0, f"{name}\n{v:.0f}兆円", ha="center", va="center", color="white", fontsize=10.5)
        x += v
    ax.text(x + 1, 0, f"計{x:.0f}兆円", va="center")
    for i, v in ((1, r["net_package"]), (2, r["room"]["financial"])):
        ax.barh(i, v, color=GRAY, height=0.5)
        ax.text(v + 1, i, f"{v:.0f}兆円", va="center")
    ax.set_yticks(range(3), ["参政党の案の費用", "成長による税収増を\n差し引いた費用", "党のルールで\n増やせる赤字(注)"], fontsize=11)
    ax.set(xlim=(0, 100), ylim=(2.5, -0.5))
    ax.set_xlabel("1年あたり(兆円)", color="#666666")
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "tax_package.png", dpi=160)


def debt():
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for key, name, c, ls in (("package_3", "参政党の案、成長率3%", ORANGE, "--"),
                             ("package_5", "参政党の案、成長率5%", ORANGE, "-"),
                             ("rule_3", "党のルールの赤字、成長率3%", BLUE, "--"),
                             ("rule_5", "党のルールの赤字、成長率5%", BLUE, "-"),
                             ("baseline_3", "今の制度のまま、成長率3%", GRAY, "-")):
        p = {int(y): v * 100 for y, v in r["debt"][key].items()}
        ax.plot(list(p), list(p.values()), color=c, ls=ls, lw=2)
        ax.text(2040.2, p[2040] + {"package_5": 3, "rule_3": -4}.get(key, 0), f"{name}: {p[2040]:.0f}%", va="center", fontsize=10.5)
    ax.set(xlim=(2026, 2048), ylim=(130, 320), xticks=[2026, 2030, 2035, 2040])
    ax.set_ylabel("国と地方の債務残高(GDP比、%)", color="#666666")
    ax.set_xlabel("年度", color="#666666", x=0.33)
    ax.hlines(range(150, 301, 50), 2026, 2040, color="#e7e7e7", lw=0.8, zorder=0)
    clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "tax_debt.png", dpi=160)


def yen():
    """提言書の「円高」の時期と、実際の円相場。どちらの段も上が円高。"""
    def load(name):
        rows = [x for x in list(csv.reader((HERE / "raw" / name).open()))[1:] if x[1] not in ("", ".")]
        rows = [(date.fromisoformat(d), float(v)) for d, v in rows if d >= "1980"]
        return [d for d, _ in rows], [v for _, v in rows]

    spans = [(date(1982, 1, 1), date(1984, 7, 1)), (date(1987, 1, 1), date(2023, 1, 1))]
    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.4), sharex=True)
    for ax, name, title in ((axes[0], "fred_exjpus.csv", "1ドルの値段(円、上下を逆にした目盛り)"),
                            (axes[1], "fred_rnjpbis.csv", "実質実効為替レート(2020年=100)")):
        for a, b in spans:
            ax.axvspan(a, b, color="#ececec", lw=0, zorder=0)
        ax.plot(*load(name), color=BLUE, lw=2)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(axis="y", color="#d9d9d9", lw=0.6)
        ax.set_axisbelow(True)
        ax.set_xlim(date(1980, 1, 1), date(2027, 1, 1))
        clean(ax)
        ax.text(1.01, 0.97, "↑円高", transform=ax.transAxes, va="top", fontsize=11, color="#666666")
        ax.text(1.01, 0.03, "↓円安", transform=ax.transAxes, va="bottom", fontsize=11, color="#666666")
    axes[0].set_ylim(290, 50)
    axes[0].text(date(2004, 10, 1), 272, "灰色: 提言書が「円高」とした時期", ha="center", va="center", fontsize=11)
    axes[1].set_xticks([date(y, 1, 1) for y in range(1980, 2026, 5)], [f"{y}年" for y in range(1980, 2026, 5)])
    fig.tight_layout()
    fig.savefig(OUT / "tax_yen.png", dpi=160)


burden()
takehome()
package()
debt()
yen()
