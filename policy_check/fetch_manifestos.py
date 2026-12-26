"""manifesto_sources.csv の公約を取得する。取得済みは飛ばすので、途中で止まっても再実行すればよい。

元のURLが消えていれば Web Archive の、その選挙の時期に一番近い版を取る(政党は選挙後にページを消すことが多い)。
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "manifestos" / "raw"
LOG = ROOT / "manifestos" / "fetch_log.jsonl"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-client"
ARCHIVE_DATE = {"2026衆": "20260205", "2025参": "20250715"}


def file_name(row: dict) -> str:
    ext = ".pdf" if row["url"].lower().endswith(".pdf") else ".html"
    return f"{row['election']}_{row['party']}_{row['kind']}{ext}"


def get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read()
    # Web Archive の id_ は、元のサーバーが gzip で返した中身を展開せずにそのまま返すことがある
    return gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body


def looks_missing(body: bytes, is_pdf: bool) -> bool:
    if is_pdf:
        return not body.startswith(b"%PDF")
    text = body.decode("utf-8", "ignore")
    return len(body) < 2000 or "ページが見つかりませんでした" in text or "404 Not Found" in text


def archive_url(url: str, date: str) -> str | None:
    q = "https://archive.org/wayback/available?" + urllib.parse.urlencode({"url": url, "timestamp": date})
    snap = json.loads(get(q)).get("archived_snapshots", {}).get("closest")
    if not snap or not snap.get("available"):
        return None
    # id_ を付けると、Web Archive のツールバーを差し込まない元のままの中身が返る
    ts = snap["timestamp"]
    return f"https://web.archive.org/web/{ts}id_/{url}"


def fetch(row: dict) -> dict:
    out = RAW / file_name(row)
    if out.exists():
        return {"file": out.name, "status": "skip"}
    is_pdf = out.suffix == ".pdf"
    source = row["url"]
    try:
        body = get(source)
    except Exception:  # noqa: BLE001
        body = b""
    if not body or looks_missing(body, is_pdf):
        a = archive_url(row["url"], ARCHIVE_DATE[row["election"]])
        if a is None:
            return {"file": out.name, "status": "missing", "url": row["url"]}
        source, body = a, get(a, timeout=120)
        if looks_missing(body, is_pdf):
            return {"file": out.name, "status": "missing", "url": a}
    out.write_bytes(body)
    return {"file": out.name, "status": "ok", "source": source, "sha256": hashlib.sha256(body).hexdigest(),
            "retrieved": time.strftime("%Y-%m-%d")}


def to_text(path: Path) -> None:
    txt = path.with_suffix(".txt")
    if txt.exists():
        return
    if path.suffix == ".pdf":
        # -layout は段組みの隣り合う段を1行に混ぜてしまう
        subprocess.run(["pdftotext", "-raw", str(path), str(txt)], check=True)
    else:
        import html
        import re
        s = path.read_text("utf-8", "ignore")
        s = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", "", s)
        s = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h\d|tr)>", "\n", s)
        s = html.unescape(re.sub(r"<[^>]+>", "", s))
        txt.write_text("\n".join(l.strip() for l in s.splitlines() if l.strip()), "utf-8")


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "manifesto_sources.csv", encoding="utf-8")))
    for row in rows:
        try:
            r = fetch(row)
        except Exception as e:  # noqa: BLE001
            r = {"file": file_name(row), "status": "error", "error": repr(e)}
        if r["status"] != "skip":
            with open(LOG, "a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(r["file"], r["status"], file=sys.stderr)
        if (RAW / r["file"]).exists():
            to_text(RAW / r["file"])
        time.sleep(1)
