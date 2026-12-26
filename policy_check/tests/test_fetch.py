import gzip
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch_manifestos as fm  # noqa: E402


def test_file_name():
    assert fm.file_name({"election": "2026衆", "party": "参政", "kind": "詳細", "url": "https://x/a.PDF"}) == "2026衆_参政_詳細.pdf"
    assert fm.file_name({"election": "2026衆", "party": "参政", "kind": "簡易", "url": "https://x/a/"}) == "2026衆_参政_簡易.html"


def test_looks_missing():
    assert fm.looks_missing(b"<html>short</html>", False)
    assert fm.looks_missing(("x" * 3000 + "ページが見つかりませんでした").encode(), False)
    assert fm.looks_missing(("x" * 3000 + "404 Not Found").encode(), False)
    assert not fm.looks_missing(b"x" * 3000, False)
    assert not fm.looks_missing(b"x" * 2000, False)
    assert fm.looks_missing(b"x" * 1999, False)
    assert fm.looks_missing(b"<html>", True)
    assert not fm.looks_missing(b"%PDF-1.7", True)


def test_get_decompresses_gzip(monkeypatch):
    class R:
        def __init__(self, b): self.b = b
        def read(self): return self.b
        def __enter__(self): return self
        def __exit__(self, *a): return False
    monkeypatch.setattr(fm.urllib.request, "urlopen", lambda req, timeout: R(gzip.compress("本文".encode())))
    assert fm.get("http://x").decode() == "本文"
    monkeypatch.setattr(fm.urllib.request, "urlopen", lambda req, timeout: R(b"plain"))
    assert fm.get("http://x") == b"plain"


def test_to_text_html(tmp_path):
    p = tmp_path / "a.html"
    p.write_text("<html><script>var x=1;</script><style>p{}</style><p>一行目</p><div>二&amp;行目<br>三</div></html>", "utf-8")
    fm.to_text(p)
    assert (tmp_path / "a.txt").read_text("utf-8") == "一行目\n二&行目\n三"


def test_archive_url(monkeypatch):
    seen = {}

    def fake_get(q, timeout=60):
        seen["q"] = q
        return b'{"archived_snapshots": {"closest": {"available": true, "timestamp": "20260206183816"}}}'
    monkeypatch.setattr(fm, "get", fake_get)
    assert fm.archive_url("https://a.jp/p/", "20260205") == "https://web.archive.org/web/20260206183816id_/https://a.jp/p/"
    assert seen["q"] == "https://archive.org/wayback/available?url=https%3A%2F%2Fa.jp%2Fp%2F&timestamp=20260205"
    monkeypatch.setattr(fm, "get", lambda q, timeout=60: b'{"archived_snapshots": {}}')
    assert fm.archive_url("https://a.jp/", "2026") is None
    monkeypatch.setattr(fm, "get", lambda q, timeout=60: b'{"archived_snapshots": {"closest": {"available": false, "timestamp": "1"}}}')
    assert fm.archive_url("https://a.jp/", "2026") is None


ROW = {"election": "2026衆", "party": "参政", "kind": "簡易", "url": "https://a.jp/p/"}
GOOD = b"x" * 3000


def test_fetch_live(monkeypatch, tmp_path):
    monkeypatch.setattr(fm, "RAW", tmp_path)
    monkeypatch.setattr(fm, "get", lambda u, timeout=60: GOOD)
    r = fm.fetch(ROW)
    assert r["status"] == "ok" and r["source"] == ROW["url"] and r["file"] == "2026衆_参政_簡易.html"
    assert len(r["sha256"]) == 64
    assert (tmp_path / r["file"]).read_bytes() == GOOD
    assert fm.fetch(ROW) == {"file": "2026衆_参政_簡易.html", "status": "skip"}


def test_fetch_falls_back_to_archive(monkeypatch, tmp_path):
    monkeypatch.setattr(fm, "RAW", tmp_path)
    calls = []

    def fake_get(u, timeout=60):
        calls.append((u, timeout))
        if u == ROW["url"]:
            raise OSError("gone")
        return GOOD
    monkeypatch.setattr(fm, "get", fake_get)
    monkeypatch.setattr(fm, "archive_url", lambda u, d: f"ARCH/{d}/{u}")
    r = fm.fetch(ROW)
    assert r["status"] == "ok" and r["source"] == "ARCH/20260205/https://a.jp/p/"
    assert calls[-1] == ("ARCH/20260205/https://a.jp/p/", 120)


def test_fetch_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(fm, "RAW", tmp_path)
    monkeypatch.setattr(fm, "get", lambda u, timeout=60: b"short")
    monkeypatch.setattr(fm, "archive_url", lambda u, d: None)
    assert fm.fetch(ROW) == {"file": "2026衆_参政_簡易.html", "status": "missing", "url": ROW["url"]}
    monkeypatch.setattr(fm, "archive_url", lambda u, d: "ARCH")
    assert fm.fetch(ROW) == {"file": "2026衆_参政_簡易.html", "status": "missing", "url": "ARCH"}
    assert not (tmp_path / "2026衆_参政_簡易.html").exists()


def test_fetch_404_page_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(fm, "RAW", tmp_path)
    monkeypatch.setattr(fm, "get", lambda u, timeout=60: GOOD + "ページが見つかりませんでした".encode() if u == ROW["url"] else GOOD)
    monkeypatch.setattr(fm, "archive_url", lambda u, d: "ARCH")
    assert fm.fetch(ROW)["source"] == "ARCH"


def test_get_sends_user_agent(monkeypatch):
    seen = {}

    class R:
        def read(self): return b"ok"
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake(req, timeout):
        seen["ua"], seen["url"], seen["t"] = req.get_header("User-agent"), req.full_url, timeout
        return R()
    monkeypatch.setattr(fm.urllib.request, "urlopen", fake)
    fm.get("http://x/y", timeout=7)
    assert seen == {"ua": fm.UA, "url": "http://x/y", "t": 7}
    fm.get("http://x/y")
    assert seen["t"] == 60


def test_to_text_pdf_skips_existing(tmp_path):
    p = tmp_path / "a.pdf"
    p.write_bytes(b"%PDF")
    (tmp_path / "a.txt").write_text("既存", "utf-8")
    fm.to_text(p)
    assert (tmp_path / "a.txt").read_text("utf-8") == "既存"


def test_fetch_pdf_url_returning_html_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(fm, "RAW", tmp_path)
    row = dict(ROW, url="https://a.jp/x.pdf")
    monkeypatch.setattr(fm, "get", lambda u, timeout=60: GOOD if u == row["url"] else b"%PDF-1.4" + GOOD)
    monkeypatch.setattr(fm, "archive_url", lambda u, d: "ARCH")
    r = fm.fetch(row)
    assert r["source"] == "ARCH" and r["file"].endswith(".pdf")
    monkeypatch.setattr(fm, "get", lambda u, timeout=60: GOOD)
    (tmp_path / r["file"]).unlink()
    assert fm.fetch(row)["status"] == "missing"


def test_fetch_records_date(monkeypatch, tmp_path):
    import re
    monkeypatch.setattr(fm, "RAW", tmp_path)
    monkeypatch.setattr(fm, "get", lambda u, timeout=60: GOOD)
    assert re.fullmatch(r"20\d{2}-\d{2}-\d{2}", fm.fetch(ROW)["retrieved"])


def test_looks_missing_tolerates_bad_bytes():
    assert not fm.looks_missing(b"\xff" * 3000, False)


def test_to_text_pdf_calls_pdftotext(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(fm.subprocess, "run", lambda args, check: seen.update(args=args, check=check))
    p = tmp_path / "a.pdf"
    p.write_bytes(b"%PDF")
    fm.to_text(p)
    assert seen == {"args": ["pdftotext", "-raw", str(p), str(tmp_path / "a.txt")], "check": True}


def test_archive_url_without_snapshots_key(monkeypatch):
    monkeypatch.setattr(fm, "get", lambda q, timeout=60: b"{}")
    assert fm.archive_url("https://a.jp/", "2026") is None


def test_to_text_html_bad_bytes(tmp_path):
    p = tmp_path / "a.html"
    p.write_bytes(b"<p>\xff\xe6\x9c\xac</p>")
    fm.to_text(p)
    assert (tmp_path / "a.txt").read_text("utf-8") == "本"
