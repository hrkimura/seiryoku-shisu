import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import claims  # noqa: E402


def test_has_number_ignores_years_and_articles():
    assert not claims.has_number("2025年に実施する")
    assert not claims.has_number("2025年度から")
    assert not claims.has_number("財政法第4条を改正")
    assert not claims.has_number("財政法4条を改正")
    assert not claims.has_number("第7次計画")
    assert claims.has_number("2025年に38%")
    assert claims.has_number("月10万円")
    assert claims.has_number("月１０万円")  # 全角
    assert not claims.has_number("倍増する")


def test_sentences_join_wrapped_lines_and_split_bullets():
    text = "食料自給率を\n倍増する。次に\n進む。\n・消費税廃止\n・GDP1,000兆円"
    assert claims.sentences(text) == ["食料自給率を倍増する。", "次に進む。", "・消費税廃止", "・GDP1,000兆円"]


def test_blank_line_starts_new_sentence():
    assert claims.sentences("見出し\n\n本文です。") == ["見出し", "本文です。"]


def test_numbered_line_starts_new_sentence():
    assert claims.sentences("前の行\n1. 次の項目") == ["前の行", "1. 次の項目"]


def test_mask_longest_first():
    assert claims.mask("自由民主党と自民と参政党") == "○○と○○と○○"
    assert claims.mask("日本保守党") == "○○"


def test_main_documents_picks_longest_and_excludes(tmp_path):
    (tmp_path / "2026衆_参政_簡易.txt").write_text("短い", "utf-8")
    (tmp_path / "2026衆_参政_詳細.txt").write_text("こちらの方が長い文書", "utf-8")
    (tmp_path / "2025参_自民_政策集PDF.txt").write_text("とても長い" * 100, "utf-8")
    (tmp_path / "2025参_自民_公約PDF.txt").write_text("公約", "utf-8")
    d = claims.main_documents(tmp_path)
    assert d[("2026衆", "参政")].name == "2026衆_参政_詳細.txt"
    assert d[("2025参", "自民")].name == "2025参_自民_公約PDF.txt"
    assert len(d) == 2


def test_main_documents_counts_without_spaces(tmp_path):
    (tmp_path / "2026衆_参政_a.txt").write_text("あ い う え お か き", "utf-8")
    (tmp_path / "2026衆_参政_b.txt").write_text("あいうえおかきく", "utf-8")
    assert claims.main_documents(tmp_path)[("2026衆", "参政")].name == "2026衆_参政_b.txt"


def test_extract_dedupes_and_blind_shuffles(tmp_path):
    p = tmp_path / "2026衆_参政_詳細.txt"
    p.write_text("参政党は38%にする。\n\n参政党は38%にする。\n\n数字なし。\n\n月10万円。", "utf-8")
    d = claims.extract({("2026衆", "参政"): p})
    assert list(d["sentence"]) == ["参政党は38%にする。", "月10万円。"]
    assert list(d["id"]) == [0, 1]
    assert set(d.columns) == {"id", "election", "party", "doc", "sentence"}
    b = claims.blind(d, seed=1)
    assert set(b.columns) == {"id", "sentence"}
    assert "参政" not in "".join(b["sentence"])
    assert sorted(b["id"]) == [0, 1]
    big = pd.DataFrame({"id": range(50), "sentence": [str(i) for i in range(50)]})
    assert list(claims.blind(big)["id"]) != list(range(50))
    assert list(claims.blind(big)["id"]) == list(claims.blind(big)["id"])


def test_main_documents_tie_keeps_first_in_name_order(tmp_path):
    (tmp_path / "2026衆_参政_a.txt").write_text("同じ長さ", "utf-8")
    (tmp_path / "2026衆_参政_b.txt").write_text("同じ長さ", "utf-8")
    assert claims.main_documents(tmp_path)[("2026衆", "参政")].name == "2026衆_参政_a.txt"


def test_sentences_collapse_spaces():
    assert claims.sentences("GDP 1,000  兆円\tに") == ["GDP 1,000 兆円 に"]


def test_extract_id_first_column(tmp_path):
    p = tmp_path / "2026衆_参政_詳細.txt"
    p.write_text("月10万円。", "utf-8")
    assert list(claims.extract({("2026衆", "参政"): p}).columns)[0] == "id"


def test_nikkei_copy_skipped_when_party_pdf_has_same_pages(tmp_path, monkeypatch):
    pages = {"2025参_自民_公約PDF.pdf": 12, "2025参_自民_日経.pdf": 12, "2026衆_国民_日経.pdf": 20, "2026衆_国民_詳細.pdf": 19}
    for n in pages:
        (tmp_path / n).write_bytes(b"%PDF")
    monkeypatch.setattr(claims, "pdf_pages", lambda p: pages[p.name])
    (tmp_path / "2025参_自民_公約PDF.txt").write_text("短い", "utf-8")
    (tmp_path / "2025参_自民_日経.txt").write_text("こちらが長いが写し", "utf-8")
    (tmp_path / "2026衆_国民_詳細.txt").write_text("短い", "utf-8")
    (tmp_path / "2026衆_国民_日経.txt").write_text("ページ数が違うので使う", "utf-8")
    assert claims.nikkei_copies(tmp_path) == {"2025参_自民_日経.txt"}
    d = claims.main_documents(tmp_path)
    assert d[("2025参", "自民")].name == "2025参_自民_公約PDF.txt"
    assert d[("2026衆", "国民")].name == "2026衆_国民_日経.txt"


def test_pdf_pages(tmp_path):
    assert claims.pdf_pages(tmp_path / "none.pdf") is None
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"not a pdf")
    assert claims.pdf_pages(p) is None


def test_pdf_pages_real_pdf():
    assert claims.pdf_pages(Path(__file__).parent / "data" / "two_pages.pdf") == 2


def test_nikkei_copy_kept_without_party_pdf(tmp_path, monkeypatch):
    (tmp_path / "2026衆_社民_日経.pdf").write_bytes(b"%PDF")
    monkeypatch.setattr(claims, "pdf_pages", lambda p: 8)
    assert claims.nikkei_copies(tmp_path) == set()


@pytest.mark.parametrize("s", [
    "468. アフリカとの関係を強める", "6-1. 技術開発の支援", "## 3)人材の育成", "1.(憲法と自衛隊)", "する。8.教育と福祉",
    "①手取りを増やす", "(1)の②を参照", "詳細はP15の1の(1)", "詳細はP.18", "令和7年 選挙公約", "平成 30 年度の決算",
    "4月1日に施行", "CO2を減らす", "G7と協調", "[科学](https://a.jp/view/15_x)", "https://a.jp/policy/#9", '<img width="600">を見る',
    "5、暮らしの安心", "【12 本の矢】113.国民健康保険", "令 和 7 年 選 挙",
])
def test_has_number_ignores_labels(s):
    assert not claims.has_number(s)


@pytest.mark.parametrize("s", [
    "468. 自給率を50%にする", "3. 100人を増やす", "1.5度目標", "①月10万円", "約 6 割", "4月から", "GDP2%", "(11時間)の休息",
    "https://a.jp/1 で3割", "1,500円", "(1)5兆円", "18歳", "CO2を46%減らす", "GDP比2.5", "2、3人", "10)の後も5人",
])
def test_has_number_keeps_quantities(s):
    assert claims.has_number(s)


def test_drop_furniture_removes_page_numbers_and_running_heads():
    pages = [f"{i}\n公約 2026\n見出し{'あいうえ'[i]}\n本文{'かきくけ'[i]}\n中\n続き\n月1\n0\n万円\n最後{'さしすせ'[i]}\n末{'たちつて'[i]}\n{i + 9}" for i in range(4)]
    out = claims.drop_furniture("\f".join(pages)).splitlines()
    assert out[:9] == ["見出しあ", "本文か", "中", "続き", "月1", "0", "万円", "最後さ", "末た"]
    assert len(out) == 36


def test_drop_furniture_needs_three_repeats_at_page_edge():
    two = "同じ\n本文a\f同じ\n本文b"
    assert claims.drop_furniture(two) == "同じ\n本文a\n同じ\n本文b"
    middle = "\f".join(f"{c}1\n{c}2\n{c}3\n中ほど\n{c}4\n{c}5\n{c}6" for c in "あいう")
    assert claims.drop_furniture(middle).count("中ほど") == 3


def test_drop_furniture_threshold_is_a_third_of_pages():
    def text(k):
        return "\f".join(("柱" if i < k else "他" + "あいうえおかきくけこさし"[i]) + "\n本文" + "アイウエオカキクケコサシ"[i] for i in range(12))
    assert "柱" in claims.drop_furniture(text(3))
    assert "柱" not in claims.drop_furniture(text(4))


def test_drop_furniture_keeps_text_without_pages():
    assert claims.drop_furniture("1\n\n本文\n2") == "1\n\n本文\n2"


def test_lone_middle_dot_is_not_a_bullet():
    assert claims.sentences("賃上げ\n・\n雇用を守る。") == ["賃上げ・雇用を守る。"]


def test_circled_number_starts_new_sentence():
    assert claims.sentences("前の項目\n②次の項目\n⑳最後") == ["前の項目", "(2)次の項目", "(20)最後"]


def test_site_button_splits_and_disappears():
    assert claims.sentences("前。💬 このセクションへの提案を見る（72件）5.災害") == ["前。", "5.災害"]


def test_extract_drops_running_heads(tmp_path):
    p = tmp_path / "2026衆_参政_詳細.txt"
    p.write_text("\f".join(f"{i}頁の柱\n{c}に月{i}万円。" for i, c in enumerate("甲乙丙", 1)), "utf-8")
    assert list(claims.extract({("2026衆", "参政"): p})["sentence"]) == ["甲に月1万円。", "乙に月2万円。", "丙に月3万円。"]


def test_drop_furniture_long_heading_anywhere():
    text = "\f".join(f"{c}1\n{c}2\n{c}3\n令和7年選挙公約 {i}\n短い柱\n{c}4\n{c}5\n{c}6" for i, c in enumerate("あいう"))
    out = claims.drop_furniture(text)
    assert "選挙公約" not in out and out.count("短い柱") == 3


def test_heading_and_unspaced_item_number_start_new_sentence():
    assert claims.sentences("前の行\n【12本の矢】\n113.国保\n1.5倍") == ["前の行", "【12本の矢】", "113.国保1.5倍"]


def test_extract_skips_text_without_japanese(tmp_path):
    p = tmp_path / "2026衆_参政_詳細.txt"
    p.write_text("3 4\n\n© 20 Party.\n\n5%増", "utf-8")
    assert list(claims.extract({("2026衆", "参政"): p})["sentence"]) == ["5%増"]


def test_exclamation_and_question_end_sentence_but_not_in_url():
    assert claims.sentences("税率ゼロ！防衛増税？次に") == ["税率ゼロ!", "防衛増税?", "次に"]
    assert claims.sentences("https://a.jp/x?id=3を見る") == ["https://a.jp/x?id=3を見る"]
    assert claims.sentences("GO!\n次の行") == ["GO!", "次の行"]


def test_drop_furniture_edge_is_three_lines():
    def doc(at):  # 各ページ12行のうち、at行目だけが共通の短い行
        return "\f".join("\n".join("柱" if j == at else f"{c}{'アイウエオカキクケコサシ'[j]}" for j in range(12)) for c in "甲乙丙")
    assert [("柱" in claims.drop_furniture(doc(at))) for at in (0, 2, 3, 8, 9, 11)] == [False, False, True, True, False, False]


def test_drop_furniture_long_heading_length_boundary():
    def doc(word):
        return "\f".join("\n".join([f"{c}{k}" for k in "アイウエ"] + [word] + [f"{c}{k}" for k in "カキクケ"]) for c in "甲乙丙")
    assert "五文字の柱" in claims.drop_furniture(doc("五文字の柱"))
    assert "六文字ある柱" not in claims.drop_furniture(doc("六文字ある柱"))


def test_web_page_lines_are_not_joined(tmp_path):
    assert claims.sentences("月10万円\n5%減税💬 このセクションへの提案を見る(2件)次", wrapped=False) == ["月10万円", "5%減税", "次"]
    p = tmp_path / "2026衆_参政_詳細.txt"
    p.write_text("月10万円\n5%減税", "utf-8")
    assert list(claims.extract({("2026衆", "参政"): p})["sentence"]) == ["月10万円", "5%減税"]
    p.with_suffix(".pdf").write_bytes(b"%PDF")
    assert list(claims.extract({("2026衆", "参政"): p})["sentence"]) == ["月10万円5%減税"]


def test_contents_lines_are_dropped():
    assert claims.sentences("前の行\n教育 ...... 12\n次の行\n待って.....3人") == ["前の行", "次の行待って.....3人"]
