"""日本人の取り分と、参政党の挙げる費用が等しくなる外国人の割合(損益分岐点)。

日本人の取り分(外国人住民1人あたり):
- Borjas (1995) の移民余剰 ½·s·|e|·m²·国民所得 を外国人住民の数(m に比例)で割ると m に比例する。
- Doi & Suzuki: 現在の外国人の働き手がいることによる日本人の厚生の増加 0.07〜0.14%(労働市場の鎖国との比較)。
  国民所得に掛けて円にし、Borjas と同じく m の2乗に比例すると仮定して他の m に広げる(仮定)。
費用(外国人住民1人あたり)は ledger.py の合計(低・中・高)で、m によらず一定と仮定する。
財政(税・社会保険料と給付)は含めない。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import ledger

ROOT = Path(__file__).resolve().parent
DOI_SUZUKI_GAIN = (0.0007, 0.0010, 0.0014)   # 日本人の厚生の増加(国民所得に対する割合)、Table 6 の範囲と中ほど


def setup() -> dict:
    na = ledger.national_accounts()
    m0 = ledger.FOREIGN_WORKERS / na["workers"]
    s = na["comp"] / na["ni"]
    residents_per_worker = ledger.FOREIGN_RESIDENTS / ledger.FOREIGN_WORKERS
    cost = ledger.main().set_index("項目").loc["費用の合計", ["低", "中", "高"]].astype(float)
    return {"ni": na["ni"], "workers": na["workers"], "m0": m0, "s": s, "rpw": residents_per_worker, "cost": cost}


def gain_per_resident_borjas(m: np.ndarray, e: float, p: dict) -> np.ndarray:
    surplus = 0.5 * p["s"] * abs(e) * m ** 2 * p["ni"]
    residents = m * p["workers"] * p["rpw"]
    return surplus / residents


def gain_per_resident_ds(m: np.ndarray, g0: float, p: dict) -> np.ndarray:
    surplus = g0 * p["ni"] * (m / p["m0"]) ** 2
    residents = m * p["workers"] * p["rpw"]
    return surplus / residents


def breakeven_m(gain_at_m0: float, cost: float, m0: float) -> float:
    """1人あたりの取り分は m に比例するので、取り分=費用 となる m は m0×費用÷取り分。"""
    return m0 * cost / gain_at_m0


def table() -> pd.DataFrame:
    p = setup()
    rows = []
    gains = {f"Borjas e={e}": float(gain_per_resident_borjas(np.array(p["m0"]), e, p)) for e in (-0.1, -0.3, -1.0)}
    gains.update({f"Doi&Suzuki {g:.2%}": float(gain_per_resident_ds(np.array(p["m0"]), g, p)) for g in DOI_SUZUKI_GAIN})
    for name, g in gains.items():
        for lvl in ("低", "中", "高"):
            rows.append({"日本人の取り分": name, "取り分(万円/人)": g / 1e4, "費用": lvl,
                         "費用(万円/人)": p["cost"][lvl] / 1e4,
                         "損益分岐の割合(働き手の%)": 100 * breakeven_m(g, p["cost"][lvl], p["m0"])})
    return pd.DataFrame(rows)


def figure(path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    from figures import BG, GRID, INK, INK2, S1, S2, _style
    _style()
    p = setup()
    m = np.linspace(0.005, 0.20, 200)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.fill_between(100 * m, p["cost"]["低"] / 1e4, p["cost"]["高"] / 1e4, color=INK2, alpha=0.15, lw=0)
    ax.axhline(p["cost"]["中"] / 1e4, color=INK2, lw=1.5, ls="--")
    ax.text(19.8, p["cost"]["高"] / 1e4 + 0.8, "参政党の挙げる費用(帯は低〜高)", ha="right", fontsize=9, color=INK2)
    lo, hi = (gain_per_resident_borjas(m, e, p) / 1e4 for e in (-0.1, -1.0))
    ax.fill_between(100 * m, lo, hi, color=S1, alpha=0.18, lw=0)
    ax.plot(100 * m, gain_per_resident_borjas(m, -0.3, p) / 1e4, color=S1, lw=2, label="日本人の取り分: Borjasの公式(帯はe=-0.1〜-1)")
    lo, hi = (gain_per_resident_ds(m, g, p) / 1e4 for g in (DOI_SUZUKI_GAIN[0], DOI_SUZUKI_GAIN[2]))
    ax.fill_between(100 * m, lo, hi, color=S2, alpha=0.18, lw=0)
    ax.plot(100 * m, gain_per_resident_ds(m, DOI_SUZUKI_GAIN[1], p) / 1e4, color=S2, lw=2,
            label="日本人の取り分: Doi & Suzukiの値から外挿")
    ax.axvline(100 * p["m0"], color=INK, lw=1)
    ax.text(100 * p["m0"] + 0.3, ax.get_ylim()[1] * 0.02 + 40, f"現在 {100 * p['m0']:.1f}%", fontsize=9, color=INK)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 60)
    ax.set_xlabel("働き手に占める外国人の割合(%)")
    ax.set_ylabel("外国人住民1人あたり(万円/年)")
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    t = table()
    t.to_csv(ROOT / "output" / "breakeven.csv", index=False)
    pd.set_option("display.width", 200)
    print(t.round(2).to_string(index=False))
    figure(ROOT / "output" / "figs" / "fig_breakeven.png")
