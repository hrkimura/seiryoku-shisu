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


def design_rows():
    """治安を確かめた方法ごとの推定。県は窃盗と刑法犯の総数、市区町村は窃盗の内訳がないので刑法犯の総数だけ。"""
    main = pd.read_csv(OUT / "crime_results.csv")
    rob = pd.read_csv(OUT / "crime_robust.csv")
    cov = pd.read_csv(OUT / "covid_shock.csv")
    ind = pd.read_csv(OUT / "industry_shiftshare.csv")
    muni = pd.read_csv(OUT / "muni_results.csv")
    syn = pd.read_csv(OUT / "synth_summary.csv", index_col=0).iloc[:, 0]
    ext = pd.read_csv(OUT / "crime_robust_extra.csv").rename(columns={"結果": "outcome", "式": "spec", "係数": "coef", "下": "lo", "上": "hi"})
    pick = lambda d, **kw: d.loc[np.logical_and.reduce([d[k] == v for k, v in kw.items()])].iloc[0]
    log = lambda r: (r.coef, r.lo, r.hi)
    both = lambda d, **kw: {"窃盗": log(pick(d, outcome="theft", **kw)), "刑法犯の総数": log(pick(d, outcome="total", **kw))}
    return [
        ("県・事前に決めた計算", both(main, spec="主(割合1pt)", method="操作変数")),
        ("県・平均への回帰を除く(後から足した)", both(rob, spec="初期の犯罪率×年(割合1pt)", method="操作変数")),
        ("県・同上を人口で重みづけ(後から足した)", both(ext, spec="2014年の人口で重みづけ")),
        ("県・コロナ後の再開(2021→25年)", both(cov, period="再開 2021→2025", method="操作変数")),
        ("県・業種の構成から予想", both(ind, spec="2014年の犯罪率×年")),
        ("市区町村・回帰(2019→25年)", {"刑法犯の総数": log(pick(muni, spec="主(県FE+初期の犯罪率・人口・外国人割合)", method="最小二乗"))}),
        ("市区町村・急増した38の町", {"刑法犯の総数": (syn["per_pt"], syn["lo"], syn["hi"])}),
    ]


def designs_figure():
    _style()
    rows = design_rows()
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    y = np.arange(len(rows))[::-1]
    style = {"窃盗": (S1, "o", 0.16), "刑法犯の総数": (S2, "s", -0.16)}
    seen = set()
    for i, (name, ests) in enumerate(rows):
        for kind, (b, lo, hi) in ests.items():
            c, m, off = style[kind]
            yy = y[i] + (off if len(ests) > 1 else 0)
            ax.plot([_pct(lo), _pct(hi)], [yy] * 2, color=c, lw=2, solid_capstyle="round")
            ax.plot(_pct(b), yy, m, color=c, ms=8, mec=BG, mew=2, label=kind if kind not in seen else None)
            seen.add(kind)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_xlabel("外国人の割合が1ポイント上がったときの変化(%)。点=推定、線=95%区間")
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "fig_crime_designs.png", dpi=200)


def police_rows():
    """外国人の割合1ptあたりの、警察の人員と窃盗の認知・検挙(操作変数、2014年の値×年)。"""
    pol = pd.read_csv(OUT / "police_check.csv")
    dec = pd.read_csv(OUT / "police_decompose.csv")
    p = pol[(pol.outcome.str.startswith("警察の人員")) & (pol.spec == "+2014年の値×年") & (pol.method == "操作変数")].iloc[0]
    pick = lambda part: dec[(dec.kind == "theft") & (dec.spec == "2014年の値×年") & (dec.part == part)].iloc[0]
    return [("人口あたりの警察の職員", (p.coef, p.lo, p.hi))] + [
        (name, (r.coef, r.lo, r.hi)) for name, r in
        [("窃盗の認知件数", pick("認知件数(分母)")), ("窃盗の検挙件数", pick("検挙件数(分子)")), ("窃盗の検挙率", pick("検挙率(log)"))]]


def police_figure():
    _style()
    rows = police_rows()
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    y = np.arange(len(rows))[::-1]
    for i, (name, (b, lo, hi)) in enumerate(rows):
        ax.plot([_pct(lo), _pct(hi)], [y[i]] * 2, color=S1, lw=2, solid_capstyle="round")
        ax.plot(_pct(b), y[i], "o", color=S1, ms=8, mec=BG, mew=2)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("外国人の割合が1ポイント上がったときの変化(%)。点=推定、線=95%区間")
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "fig_police.png", dpi=200)


def economy_figure():
    _style()
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    panel(ax, econ_rows(), "", ["県・年度の固定効果のみ", "+2014年度の値×年度(事前の計画)"], "upper right")
    ax.set_xlim(-10.5, 22)
    ax.set_xlabel("外国人の割合が1ポイント上がったときの変化(%)。点=操作変数の推定、線=95%区間")
    fig.tight_layout()
    fig.savefig(OUT / "figs" / "fig_economy.png", dpi=200)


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
    designs_figure()
    economy_figure()
    police_figure()
