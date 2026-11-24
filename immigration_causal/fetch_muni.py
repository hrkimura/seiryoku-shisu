"""市区町村別の刑法犯認知件数の元資料(県警・県のPDF/Excel)を取得する。
muni_sources.csv の行ごとに取り、既にあるファイルは取り直さない(途中で止まっても続きから再開できる)。"""
from __future__ import annotations

import csv
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "data" / "raw" / "muni_crime"
SOURCES = ROOT / "muni_sources.csv"


def fetch(url: str, path: Path, tries: int = 3) -> bool:
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=60).read()
            if data[:15].lower().startswith((b"<!doctype html", b"<html")) and not url.endswith((".html", ".htm")):
                raise ValueError("HTMLが返った")
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(path)
            return True
        except Exception as e:  # ネットワーク切断・休止明けを想定して待って再試行
            print(f"  失敗 {k + 1}/{tries}: {url} {e}", file=sys.stderr)
            time.sleep(5 * (k + 1))
    return False


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    ng = 0
    with SOURCES.open() as f:
        for r in csv.DictReader(f):
            path = DEST / r["file"]
            if path.exists():
                continue
            ok = fetch(r["url"], path)
            print(("OK " if ok else "NG ") + r["file"])
            ng += not ok
    return 1 if ng else 0


if __name__ == "__main__":
    sys.exit(main())
