"""元データを cache/ に取得する。取得済みのファイルは飛ばすので、途中で切れても再実行すれば続きから進む。"""
from __future__ import annotations

import urllib.request
from pathlib import Path

CACHE = Path(__file__).resolve().parent / "cache"
OWID = "https://ourworldindata.org/grapher/{}.csv?v=1&csvType=full&useColumnShortNames=true"
SOURCES = {
    "deaths.csv": OWID.format("number-of-deaths-from-natural-disasters"),
    "damage_gdp.csv": OWID.format("economic-damages-from-natural-disasters-as-a-share-of-gdp"),
    "population.csv": OWID.format("population"),
    "gdp.json": "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.CD?format=json&per_page=20000&date=1980:2024",
    "countries.geojson": "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson",
    "quakes.csv": "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime=1976-01-01"
                  "&endtime=2025-12-31T23:59:59&minmagnitude=6&orderby=time-asc",
    "gcmt.ndk": "https://www.ldeo.columbia.edu/~gcmt/projects/CMT/catalog/jan76_dec20.ndk",
}


def fetch_all() -> None:
    CACHE.mkdir(exist_ok=True)
    for name, url in SOURCES.items():
        path = CACHE / name
        if path.exists():
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as r:
            body = r.read()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(body)
        tmp.rename(path)
        print(name, len(body))


if __name__ == "__main__":
    fetch_all()
