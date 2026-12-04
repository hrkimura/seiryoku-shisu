"""次の回(参政党の支持と治安の感じ方)の図: 刑法犯の認知件数の推移と、「ここ10年で治安が悪くなった」と思う人の割合。"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import openpyxl  # noqa: E402
import pandas as pd  # noqa: E402

import figures  # noqa: E402

ROOT = Path(__file__).resolve().parent
HAKUSYO = ROOT / "data" / "raw" / "hakusyo" / "hakusyo_72_1-1-1-1.xlsx"
# 「ここ10年で日本の治安は悪くなった」(「どちらかといえば」を含む)。調査の主体と方法が違うので系列を分ける
NAIKAKU = {2006: 84.3, 2012: 81.1, 2017: 60.8}   # 内閣府の世論調査(面接)。papers/japan/naikaku_chian_h24.pdf, h29.pdf
NPA = {2023: 71.9, 2024: 76.6, 2025: 79.7}       # 警察庁「治安に関するアンケート調査」(ネット)。papers/japan/npa_r7_hanzaijyosei.pdf


def recorded(path: Path | None = None) -> pd.DataFrame:
    """犯罪白書 1-1-1-1図の表から、年ごとの刑法犯・窃盗の認知件数。"""
    rows = []
    for r in openpyxl.load_workbook(path or HAKUSYO, read_only=True, data_only=True).worksheets[0].iter_rows(values_only=True):
        if isinstance(r[2], str) and r[2].endswith("年") and r[2][:4].isdigit():
            rows.append({"year": int(r[2][:4]), "total": r[3], "theft": r[4]})
    return pd.DataFrame(rows)


def series(latest: dict[int, tuple[int, int]]) -> pd.DataFrame:
    """白書の表に、白書より新しい年(犯罪統計資料)を足す。"""
    d = recorded()
    add = pd.DataFrame([{"year": y, "total": t, "theft": th} for y, (t, th) in latest.items() if y not in set(d["year"])])
    return pd.concat([d, add], ignore_index=True).sort_values("year").reset_index(drop=True)


def figure(d: pd.DataFrame, out: Path) -> None:
    figures._style()
    d = d[d["year"] >= 2000]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    a1.plot(d["year"], d["total"] / 1e4, color=figures.S1, lw=2, label="刑法犯")
    a1.plot(d["year"], d["theft"] / 1e4, color=figures.S2, lw=2, label="うち窃盗")
    a1.set_ylabel("認知件数(万件)")
    a1.set_ylim(0, None)
    a1.legend(frameon=False, fontsize=9, loc="upper center")
    for x, v in ((2002, d.set_index("year").loc[2002, "total"]), (2021, d.set_index("year").loc[2021, "total"])):
        a1.annotate(f"{v / 1e4:.0f}万件", (x, v / 1e4), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=9, color=figures.INK2)
    for xs, c, lab in ((NAIKAKU, figures.S1, "内閣府の世論調査"), (NPA, figures.S2, "警察庁のアンケート")):
        # 内閣府の調査は年が飛んでいるので、線でつながない
        a2.plot(list(xs), list(xs.values()), "o", color=c, ms=8, mec=figures.BG, mew=2, label=lab)
    a2.set_ylim(50, 90)
    a2.set_ylabel("「悪くなった」(%)")
    a2.legend(frameon=False, fontsize=9, loc="lower left")
    for ax in (a1, a2):
        ax.axvspan(2022, 2025, color=figures.GRID, alpha=0.6, lw=0)
        ax.grid(axis="y", color=figures.GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a1.text(2023.5, 8, "参政党が\n伸びた時期", ha="center", fontsize=8, color=figures.INK2)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


if __name__ == "__main__":
    latest = pd.read_csv(ROOT / "output" / "crime_pref_year.csv").groupby("year")[["total", "theft"]].sum()
    d = series({y: (int(r.total), int(r.theft)) for y, r in latest.iterrows()})
    d.to_csv(ROOT / "output" / "crime_national_long.csv", index=False)
    figure(d, ROOT / "output" / "figs" / "fig_chian_trend.png")
