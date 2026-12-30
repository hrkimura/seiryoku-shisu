"""提言書の「円高ダミー」と実際の円相場の比較。為替は四半期の平均、成長率は名目GDPの年度の伸び(%)。"""
from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).parent


def load_monthly(path: Path) -> dict[tuple[int, int], float]:
    with path.open() as f:
        rows = list(csv.reader(f))[1:]
    return {(int(d[:4]), int(d[5:7])): float(v) for d, v in rows if v not in ("", ".")}


def quarterly(monthly: dict[tuple[int, int], float]) -> dict[tuple[int, int], float]:
    """月が3つそろった四半期だけの平均。キーは(年, 四半期)。"""
    groups: dict = {}
    for (y, m), v in monthly.items():
        groups.setdefault((y, (m + 2) // 3), []).append(v)
    return {k: sum(v) / 3 for k, v in groups.items() if len(v) == 3}


def party_strong_yen(year: int, quarter: int) -> bool:
    """提言書が「円高」とした四半期(1982年1-3月期〜1984年4-6月期、1987年1-3月期〜2022年10-12月期)。"""
    return (1982, 1) <= (year, quarter) <= (1984, 2) or (1987, 1) <= (year, quarter) <= (2022, 4)


def compute() -> dict:
    reer = quarterly(load_monthly(HERE / "raw" / "fred_rnjpbis.csv"))
    q = {k: v for k, v in reer.items() if k[0] >= 1980}
    mean = sum(q.values()) / len(q)
    strong = [k for k in q if party_strong_yen(*k)]

    gdp = {int(k): v["gdp"] for k, v in json.loads((HERE / "results.json").read_text())["burden"].items()}
    return {
        "reer_mean": mean, "quarters": len(strong), "weaker_than_mean": sum(q[k] < mean for k in strong),
        "reer_1986q3": q[1986, 3], "reer_2022q4": q[2022, 4],
        "min_until_2022q4": min((v, k) for k, v in q.items() if k <= (2022, 4))[1],
        "bubble_growth": sum((gdp[y] / gdp[y - 1] - 1) * 100 for y in range(1987, 1991)) / 4,
    }


if __name__ == "__main__":
    print(json.dumps(compute(), ensure_ascii=False, indent=1))
