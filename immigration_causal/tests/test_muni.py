import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import muni_analysis as ma  # noqa: E402
import muni_crime as mc  # noqa: E402


def test_norm_variants():
    assert mc.norm(" 茅 ヶ 崎 市 ") == "茅ケ崎市"
    assert mc.norm("龍ヵ崎") == "龍カ崎"


def test_matcher_gun_ward_and_city_prefix():
    m = mc.Matcher(14)
    assert m.match("三浦郡葉山町") == m.match("葉山町") is not None
    assert m.match("横 浜 市") == "14100"
    assert m.match("鶴見区") == "14100"          # 直前の政令市の区
    assert m.match("川崎市") == "14130"
    assert m.match("鶴見区") is None              # 川崎市には鶴見区がない
    assert m.match("横浜市新しい区") == "14100"   # 一覧にない区でも「市+区」なら市にまとめる
    assert m.match("存在しない町") is None
    s = mc.Matcher(11)
    assert s.match("浦和区") == "11100"           # 県内唯一の政令市


def test_city_totals():
    rows = [("A", [10, 1]), ("A", [3, 2]), ("B", [5, 9]), ("C", [])]
    assert mc.city_totals(rows, 0, has_city_rows=True) == {"A": 10, "B": 5}
    assert mc.city_totals(rows, 0, has_city_rows=False) == {"A": 13, "B": 5}
    assert mc.city_totals(rows, 1, has_city_rows=False) == {"A": 3, "B": 9}


def test_rows_with_names():
    text = "  水   戸   市     2,961    -94    -3.1\n  茨城県総数 26,607 1\n  日 立 市  1,065  -232\n"
    rows = mc.rows_with_names(text, 8)
    assert rows[0] == ("08201", [2961, -94])
    assert rows[1][0] == "08202" and rows[1][1][0] == 1065
    assert len(rows) == 2


def test_hokkaido_blocks(monkeypatch):
    lines = []
    for name, base in (("札幌市", 100), ("石狩郡当別町", 10)):
        for k, y in enumerate(["令和３年", "令和４年", "令和５年", "令和６年", "令和７年"]):
            label = name if k == 2 else ""
            lines.append(f"{label}      {y}   {base + k:,}   5")
    monkeypatch.setattr(mc, "pdf_text", lambda p: "\n".join(lines))
    out = mc.hokkaido("x.pdf")
    assert out[2021]["01100"] == 100 and out[2025]["01100"] == 104
    assert out[2023][mc.Matcher(1).match("当別町")] == 12


def test_shizuoka_ranking(monkeypatch):
    text = ("      1 浜松 市中 央区 3,247      19.9    7 磐   田  市  661       4.0\n"
            "      2 静 岡 市 葵 区 1,476      9.0    8 焼  津   市  586       3.6\n"
            "      9 浜 松 市 浜 名 区  300   1.0\n"
            "      3 磐 田 市 999   9.9\n")
    monkeypatch.setattr(mc, "pdf_text", lambda p: text)
    out = mc.shizuoka(2024)
    m = mc.Matcher(22)
    assert out[m.match("浜松市")] == 3247 + 300
    assert out[m.match("磐田市")] == 661        # 同じ名前の2回目は数えない
    assert out[m.match("焼津市")] == 586


def test_osaka_uses_city_total_rows(monkeypatch):
    text = ("  大   阪       市   計   40,011   1\n  都   島   区   1,438   2\n  北   区   900\n"
            "  堺       市       計       6,187   3\n  北   区   500\n  豊   中   市   3,000   4\n")
    monkeypatch.setattr(mc, "pdf_text", lambda p: text)
    out = mc.osaka(2024)
    m = mc.Matcher(27)
    assert out == {"27100": 40011, "27140": 6187, m.match("豊中市"): 3000}


def test_tokyo_total_rows(tmp_path, monkeypatch):
    p = tmp_path / "13_2099.csv"
    p.write_bytes("市区町丁,総合計\n千代田区丸の内１丁目,418\n千代田区計,2532\n八王子市計,3000\n総数計,99\n".encode("cp932"))
    monkeypatch.setattr(mc, "RAW", tmp_path)
    out = mc.tokyo(2099)
    assert out == {"13101": 2532, "13201": 3000}


def test_city_code_of_ward():
    assert ma.city_code_of_ward("01101", "札幌市中央区") == "01100"
    assert ma.city_code_of_ward("01202", "函館市") == "01202"


def test_ward_city_many_wards():
    assert mc.ward_city("27128") == "27100"   # 大阪市中央区(区が10以上)
    assert mc.ward_city("27141") == "27140"   # 堺市堺区
    assert mc.ward_city("14118") == "14100"   # 横浜市都筑区
    assert mc.ward_city("14131") == "14130"   # 川崎市川崎区
    assert mc.ward_city("27100") == "27100"   # 政令市そのもの
    assert ma.city_code_of_ward("27128", "大阪市中央区") == "27100"
