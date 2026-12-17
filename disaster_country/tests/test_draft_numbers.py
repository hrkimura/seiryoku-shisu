"""下書きの数値を、計算結果から作った文と照合する。"""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "disaster_country" / "output" / "results.json"
pytestmark = pytest.mark.skipif(not RESULTS.exists(), reason="analysis.py を先に実行する")


def expected():
    r = json.loads(RESULTS.read_text())
    q, d, a, w = r["quake_share"], r["quake_density"], r["loss_all"], r["without_own_peak"]
    m, c, t = d["main"], r["concentration"]["1980"]["top1"], r["deaths_without_temperature"]
    ranks = [v["rank"] for k, v in d.items() if k != "main"]
    assert len(ranks) == 8 and d["to1999"]["rank"] == max(ranks)
    assert all(v["top"][0][0] == "Taiwan" for v in d.values())
    assert [n for n, _ in m["top"][6:8]] == ["Guatemala", "Chile"]
    p = r["quake_density_pop100k"]
    above = {n for n, _ in p["top"][:p["rank"] - 1]} - {n for n, _ in m["top"]}
    assert above == {"Vanuatu", "Solomon Islands"}
    u, tw, med = {y: q[f"usgs_{y}"] for y in ("2000_2009", "2011_2024", "1976_2025")}, m["top"][0][1], w["deaths_median_year"]
    return [
        f"2000〜2009年が{u['2000_2009']['370']:.1%}、", f"2011〜2024年が{u['2011_2024']['370']:.1%}、",
        f"50年間では{u['1976_2025']['370']:.1%}でした", f"50年間で{u['1976_2025']['1000']:.1%}にとどまります",
        f"今のUSGSの記録では{u['2000_2009']['n']:,}回", f"割合は{212 / u['2000_2009']['n']:.1%}に下がります",
        f"世界の陸地の{q['japan_land_share']:.2%}しか",
        f"日本は年{m['japan']:.2f}回、およそ{1 / m['japan']:.0f}年に1回で、{m['n']}の国・地域の中で{m['rank']}位",
        f"1位は台湾の年{tw:.2f}回で、日本の約{tw / m['japan']:.0f}倍",
        f"8通りで、日本は{min(ranks)}位から{max(ranks)}位でした", f"上に入り、日本は{p['rank']}位です",
        f"日本は{med['japan']:.1f}人で{med['rank']}位",
        f"年平均で約{a['usd']['japan'] / 1e8:.0f}億ドル", f"{a['usd']['n']}の国・地域の中で{a['usd']['rank']}位",
        f"GDPで割ると{a['pct_gdp']['japan']:.2f}%で、{a['pct_gdp']['rank']}位", f"日本は{w['pct_gdp']['rank']}位です",
        f"年平均{a['deaths_per_million']['japan']:.1f}人で、{a['deaths_per_million']['n']}の国・地域の中で{a['deaths_per_million']['rank']}位",
        f"除くと{w['deaths_per_million']['japan']:.1f}人で{w['deaths_per_million']['rank']}位",
        f"日本は{t['all']['rank']}位、最悪の年も除くと{t['without_own_peak']['rank']}位",
        f"その{r['concentration']['1980']['top2']['japan']:.0%}が1995年と2011年", f"日本では{c['japan']:.0%}です",
        f"{c['n']}の国・地域の中で{c['rank']}位"]


def test_every_number_in_the_draft_comes_from_the_results():
    text = (ROOT / "notes" / "disaster_draft.md").read_text(encoding="utf-8")
    missing = [s for s in expected() if s not in text]
    assert not missing


def test_world_bank_table_values():
    src = ROOT / "disaster_country" / "papers" / "worldbank_hotspots_2005.txt"
    if not src.exists():
        pytest.skip("報告書の本文がない")
    rows = [" ".join(line.split()) for line in src.read_text(encoding="utf-8").splitlines()]
    assert any(x.startswith("Taiwan, China 73.1 73.1 4") for x in rows)
    assert "Japan 10.5 15.3 4" in rows and any(x.startswith("Japan 38.1 48.4 4") for x in rows)
