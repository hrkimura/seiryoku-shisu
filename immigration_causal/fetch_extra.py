"""PLAN.md の 4 で使う在留外国人統計の表を e-Stat から取得する。既にあるファイルは取り直さない。"""
from __future__ import annotations

import sys
import time
import urllib.request
from pathlib import Path

DEST = Path(__file__).resolve().parent / "data" / "raw" / "zairyu_extra"
URL = "https://www.e-stat.go.jp/stat-search/file-download?statInfId={}&fileKind={}"

# 各年12月末。2018年までは市区町村別の在留資格の表がないので国籍の表を使う(総数だけ使う)。
# 2024年以降は市区町村の集計表がなく、明細のテーブルデータしかない
FILES = {
    "pref_status_2019": "000031964920",
    **{f"muni_{y}": i for y, i in {
        2014: "000029226622", 2015: "000031399597", 2016: "000031559343", 2017: "000031669242",
        2018: "000031832827", 2019: "000031966152", 2020: "000032104304", 2021: "000032213256",
        2022: "000040068662", 2023: "000040186955", 2024: "000040292373", 2025: "000040472266"}.items()},
}


def get(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 research-client"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def kind(body: bytes) -> str | None:
    if body[:2] == b"PK":
        return ".xlsx"
    if body[:4] == b"\xd0\xcf\x11\xe0":
        return ".xls"
    if body.lstrip()[:1] in (b"<",):
        return None
    return ".csv"


def fetch(name: str, sid: str) -> Path | None:
    if hits := list(DEST.glob(name + ".*")):
        return hits[0]
    for fk in (0, 4, 1):
        body = get(URL.format(sid, fk))
        if ext := kind(body):
            path = DEST / (name + ext)
            path.write_bytes(body)
            return path
    return None


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for name, sid in FILES.items():
        for attempt in range(3):
            try:
                print(name, fetch(name, sid), flush=True)
                break
            except OSError as e:
                print(name, "retry", e, file=sys.stderr, flush=True)
                time.sleep(10 * (attempt + 1))
