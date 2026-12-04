"""業種で決まる外国人の増え方を操作変数にする(PLAN.md の 4-3)。

Z_pt = Σ_k (L_pk,2015 ÷ L_k,2015) × F_kt ÷ 総人口_p,2015 × 100
- L: 2015年国勢調査の業種(大分類)別の就業者(第6-3表)
- F: 外国人雇用状況の業種別の外国人労働者(全国、各年10月末、届出状況表一覧の参考-6)
2014年の F は見つからなかったので、推定は2015〜2025年。2015年の F は2016年の対前年増減率から逆算する。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import crime_robust as cr
from estimate import fe_design, ols, tsls

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "output"
# 外国人雇用状況の区分 → 国勢調査の大分類の列名の頭の記号
SECTORS = {"建設業": "Ｄ", "製造業": "Ｅ", "情報通信業": "Ｇ", "卸売業、小売業": "Ｉ", "宿泊業、飲食サービス業": "Ｍ",
           "教育、学習支援業": "Ｏ", "医療、福祉": "Ｐ", "サービス業（他に分類されないもの）": "Ｒ"}
OTHER = "その他"
ERA = {"平成": 1988, "令和": 2018}
_NUM = r"-?[\d,]+"


def _year(s: str) -> int:
    m = re.match(r"(平成|令和)(\d+|元)年", s)
    return ERA[m.group(1)] + (1 if m.group(2) == "元" else int(m.group(2)))


def parse_reference_table(text: str) -> pd.DataFrame:
    """「［参考-６］外国人労働者数（産業別）」の表 → 年×業種の人数と対前年増減率(%)。"""
    block = text[text.index("外国人労働者数（産業別）"):]
    block = block[:block.index("注")]
    years = [_year(s) for s in re.findall(r"(?:平成|令和)(?:\d+|元)年", block)]
    rows = []
    for name in list(SECTORS) + [OTHER, "外国人労働者総数"]:
        line = next(ln for ln in block.splitlines() if ln.strip().startswith(name))
        nums = re.findall(rf"({_NUM})\s+({_NUM}(?:\.\d+)?)%", line[len(line) - len(line.lstrip()) + len(name):])
        for y, (n, r) in zip(years, nums):
            rows.append({"year": y, "sector": name, "workers": int(n.replace(",", "")), "growth": float(r) / 100})
    return pd.DataFrame(rows)


def national_workers(texts: list[str]) -> pd.DataFrame:
    """年×業種の外国人労働者(全国)。最初の年の前年は増減率から逆算する。"""
    d = pd.concat([parse_reference_table(t) for t in texts]).drop_duplicates(["year", "sector"])
    first = d["year"].min()
    back = d[d["year"] == first].assign(year=first - 1)
    back["workers"] = back["workers"] / (1 + back["growth"])
    out = pd.concat([back, d])
    return out.pivot(index="year", columns="sector", values="workers").sort_index()


def census_shares(path: Path = RAW / "census" / "industry_2015.csv") -> pd.DataFrame:
    """都道府県×業種の就業者(2015年)。「その他」は総数から8業種と分類不能を引いたもの。"""
    d = pd.read_csv(path, encoding="cp932", header=None, dtype=str)
    head = d.iloc[10].tolist()
    body = d[d[2].fillna("").str.fullmatch(r"\d{2}000") & (d[2] != "00000")]
    col = {name: next(i for i, h in enumerate(head) if isinstance(h, str) and h.startswith(mark))
           for name, mark in SECTORS.items()}
    total = head.index("総数（産業大分類）")
    unknown = next(i for i, h in enumerate(head) if isinstance(h, str) and h.startswith("Ｔ"))
    num = lambda c: pd.to_numeric(body[c]).to_numpy()
    out = pd.DataFrame({name: num(c) for name, c in col.items()}, index=body[2].str[:2].astype(int).to_numpy())
    out[OTHER] = num(total) - num(unknown) - out.sum(axis=1)
    out.index.name = "pref"
    return out


def instrument(shares: pd.DataFrame, workers: pd.DataFrame, pop2015: pd.Series) -> pd.DataFrame:
    """都道府県×年の Z と、業種ごとの成分(Rotemberg の重みに使う)。"""
    alloc = shares / shares.sum(axis=0)
    rows = []
    for y, f in workers[shares.columns].iterrows():
        comp = alloc.mul(f, axis=1).div(pop2015, axis=0) * 100
        rows.append(comp.assign(year=y).reset_index())
    d = pd.concat(rows, ignore_index=True)
    d["Z"] = d[list(shares.columns)].sum(axis=1)
    return d


def residualize(t: pd.DataFrame, cols: list[str], controls: list[str]) -> pd.DataFrame:
    x = fe_design(t, controls, ["pref", "year"])
    out = {}
    for c in cols:
        v = t[c].to_numpy(float)
        out[c] = v - x @ np.linalg.lstsq(x, v, rcond=None)[0]
    return pd.DataFrame(out)


def rotemberg(t: pd.DataFrame, y: str, sectors: list[str], controls: list[str]) -> pd.DataFrame:
    """Goldsmith-Pinkham ら (2020) の分解: 全体の推定 = Σ α_k β_k。"""
    r = residualize(t, [y, "fshare"] + sectors, controls)
    zx = {k: float(r[k] @ r["fshare"]) for k in sectors}
    total = sum(zx.values())
    return pd.DataFrame({"sector": sectors, "alpha": [zx[k] / total for k in sectors],
                         "beta": [float(r[k] @ r[y]) / zx[k] for k in sectors]})


def build(panel: pd.DataFrame) -> pd.DataFrame:
    texts = [p.read_text("utf-8") for p in sorted((RAW / "gaikokujin_koyou").glob("*beten3.txt"))]
    texts += [(RAW / "gaikokujin_koyou" / "001646131.txt").read_text("utf-8")]
    workers = national_workers(texts)
    pop2015 = panel[panel["year"] == 2015].set_index("pref")["pop"]
    z = instrument(census_shares(), workers, pop2015)
    # 2014年の行は Z が欠けるが、2014年の犯罪率×年の統制を作るために残す(推定では欠損として落ちる)
    return panel.merge(z, on=["pref", "year"], how="left")


def run(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d, ctrl = cr.add_controls(d)
    d = d.dropna(subset=["Z"]).reset_index(drop=True)
    rows, rot = [], []
    for k in ("theft", "nontheft", "total"):
        for spec, controls in [("統制なし", []), ("2014年の犯罪率×年", ctrl[k])]:
            f = tsls(d, f"y_{k}", "fshare", "Z", controls=controls)
            rows.append({"outcome": k, "spec": spec, "coef": f.coef, "se": f.se, "n": f.n, "F": f.first_stage_f})
            rot.append(rotemberg(d, f"y_{k}", [c for c in list(SECTORS) + [OTHER]], controls).assign(outcome=k, spec=spec))
    r = pd.DataFrame(rows)
    r["lo"], r["hi"] = r["coef"] - 1.96 * r["se"], r["coef"] + 1.96 * r["se"]
    return r, pd.concat(rot, ignore_index=True)


def diagnostics(d: pd.DataFrame, log_density: pd.Series) -> pd.Series:
    """Z と国籍の操作変数の変化(2015→2025)が、都市かどうか・初期の犯罪率とどれだけ相関するか。"""
    p = d.set_index(["pref", "year"])
    dz = p.xs(2025, level="year")["Z"] - p.xs(2015, level="year")["Z"]
    dn = p.xs(2025, level="year")["pred_share"] - p.xs(2015, level="year")["pred_share"]
    c0 = p.xs(2015, level="year")["y_total"]
    return pd.Series({"Z×人口密度": dz.corr(log_density), "Z×2015年の犯罪率": dz.corr(c0),
                      "Z×国籍の操作変数": dz.corr(dn), "国籍の操作変数×人口密度": dn.corr(log_density)})


if __name__ == "__main__":
    import covid_shock
    panel = pd.read_csv(OUT / "crime_panel.csv")
    d = build(panel)
    r, rot = run(d)
    r.to_csv(OUT / "industry_shiftshare.csv", index=False)
    rot.to_csv(OUT / "industry_rotemberg.csv", index=False)
    p15 = panel[panel["year"] == 2015].set_index("pref")["pop"]
    dens = np.log(p15 / covid_shock.area())
    pd.set_option("display.width", 200)
    print(r.round(4).to_string(index=False), file=sys.stderr)
    print(diagnostics(d, dens).round(3).to_string(), file=sys.stderr)
    print(rot[rot.outcome == "theft"].round(3).to_string(index=False), file=sys.stderr)
