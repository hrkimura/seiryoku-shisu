import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ocr  # noqa: E402


def test_tidy_removes_gaps_between_japanese_and_digits():
    assert ocr.tidy("月 1 0 万 円 を 支給") == "月10万円を支給"
    assert ocr.tidy("GDP 1000 兆円") == "GDP 1000兆円"
    assert ocr.tidy("New York 市") == "New York 市"  # 英字と日本語の間は詰めない
    assert ocr.tidy("Ａ Ｂ") == "ＡＢ"
    assert ocr.tidy("行 末   \n二 行") == "行末\n二行"


def test_tidy_keeps_gap_between_latin_words():
    assert ocr.tidy("One In Two Out") == "One In Two Out"
    assert ocr.tidy("a 1") == "a 1"


def test_is_image_pdf(monkeypatch, tmp_path):
    pdf = tmp_path / "a.pdf"
    monkeypatch.setattr(ocr, "pages", lambda p: {pdf: 2}[p])
    assert ocr.is_image_pdf(pdf)
    (tmp_path / "a.txt").write_text("あ" * 199 + " \n" * 50, "utf-8")
    assert ocr.is_image_pdf(pdf)
    (tmp_path / "a.txt").write_text("あ" * 200, "utf-8")
    assert not ocr.is_image_pdf(pdf)


def test_pages_real_pdf():
    assert ocr.pages(Path(__file__).parent / "data" / "two_pages.pdf") == 2


def test_pages(monkeypatch):
    class R:
        stdout = "Title: x\nPages:          62\nEncrypted: no\n"
    monkeypatch.setattr(ocr.subprocess, "run", lambda *a, **k: R())
    assert ocr.pages(Path("x.pdf")) == 62


def test_ocr_page_uses_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr, "CACHE", tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "003.txt").write_text("キャッシュ", "utf-8")
    monkeypatch.setattr(ocr.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("called")))
    assert ocr.ocr_page((Path("/x/a.pdf"), 3)) == "キャッシュ"


TSV = "level\tconf\ttext\n1\t-1\t\n5\t90\tあいう\n5\t50\tえ\n5\t10\t \n"


def test_confidence_weights_by_characters():
    assert ocr.confidence(TSV) == 80
    assert ocr.confidence("level\tconf\ttext\n1\t-1\tあ\n") == 0
    assert ocr.confidence('level\tconf\ttext\n5\t0\tあ\n5\t60\t"\n') == 30


def test_read_image(monkeypatch, tmp_path):
    calls = []

    def fake(args, **k):
        calls.append((args, k))
        Path(args[2] + ".tsv").write_text(TSV, "utf-8")
        Path(args[2] + ".txt").write_text("本文", "utf-8")
    monkeypatch.setattr(ocr.subprocess, "run", fake)
    img = tmp_path / "p.png"
    assert ocr.read_image(img, "jpn") == (80, "本文")
    assert ocr.read_image(img, "jpn_vert") == (80, "本文")
    tail = ["--psm", "3", "-c", "tessedit_create_txt=1", "-c", "tessedit_create_tsv=1"]
    assert calls[0][0] == ["tesseract", str(img), str(tmp_path / "out_jpn"), "-l", "jpn", *tail]
    assert calls[1][0][3:] == ["-l", "jpn_vert", "--tessdata-dir", str(ocr.VERT_DATA), *tail]
    assert calls[0][1]["check"] is True and calls[0][1]["env"]["OMP_THREAD_LIMIT"] == "1"


def run_page(monkeypatch, tmp_path, stem, results):
    monkeypatch.setattr(ocr, "CACHE", tmp_path / "x" / "c")
    (tmp_path / "x" / "c" / stem).mkdir(parents=True, exist_ok=True)  # 既にあってもよい
    used, cmd = [], []
    monkeypatch.setattr(ocr.subprocess, "run", lambda a, **k: cmd.append((a, k)))

    def fake(img, lang):
        used.append(lang)
        assert img.name == "p.png"
        return results[lang]
    monkeypatch.setattr(ocr, "read_image", fake)
    text = ocr.ocr_page((Path(f"/x/{stem}.pdf"), 2))
    assert (tmp_path / "x" / "c" / stem / "002.txt").read_text("utf-8") == text
    return text, used, cmd


def test_ocr_page_horizontal_only(monkeypatch, tmp_path):
    text, used, cmd = run_page(monkeypatch, tmp_path, "a", {"jpn": (10, "月 1 0 万 円")})
    assert text == "月10万円" and used == ["jpn"]
    args, k = cmd[0]
    assert args[:-1] == ["pdftoppm", "-r", "300", "-gray", "-png", "-f", "2", "-l", "2", "-singlefile", "/x/a.pdf"]
    assert args[-1].endswith("/p") and k["check"] is True


def test_ocr_page_vertical_picks_more_confident(monkeypatch, tmp_path):
    stem = "2026衆_国民_詳細"
    assert run_page(monkeypatch, tmp_path / "1", stem, {"jpn": (30, "横"), "jpn_vert": (90, "ア")})[:2] == ("ア", ["jpn", "jpn_vert"])
    assert run_page(monkeypatch, tmp_path / "2", stem, {"jpn": (90, "横"), "jpn_vert": (30, "縦")})[0] == "横"


def test_ocr_joins_pages(monkeypatch):
    monkeypatch.setattr(ocr, "pages", lambda p: {Path("a.pdf"): 3}[p])
    monkeypatch.setattr(ocr, "ocr_page", lambda a: f"{a[0]}:p{a[1]}")

    class Pool:
        def map(self, f, xs): return map(f, xs)
    assert ocr.ocr(Path("a.pdf"), Pool()) == "a.pdf:p1\n\na.pdf:p2\n\na.pdf:p3"


def test_pages_bad_pdf_raises(tmp_path):
    import subprocess
    import pytest
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"not a pdf")
    with pytest.raises(subprocess.CalledProcessError):
        ocr.pages(p)


def test_ocr_page_creates_nested_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(ocr, "CACHE", tmp_path / "x" / "y")
    monkeypatch.setattr(ocr.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(ocr, "read_image", lambda img, lang: (1, "本文"))
    ocr.ocr_page((Path("/x/a.pdf"), 1))
    assert (tmp_path / "x" / "y" / "a" / "001.txt").exists()
