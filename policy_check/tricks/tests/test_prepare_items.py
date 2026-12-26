import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prepare_items as p


def test_group_merges_near_duplicates_within_party_only():
    a = "米農家は2000年以降175万戸から53万戸へと激減しました。"
    items = [("c1", "甲", a), ("c2", "甲", "【参考】" + a), ("c3", "乙", a), ("c4", "甲", "自給率は38%です。"),
             ("c5", "甲", "米農家は、2000年以降175万戸から54万戸へと激減した。")]
    assert p.group(items) == [["c1", "c2", "c5"], ["c3"], ["c4"]]


def test_core_drops_marks_spaces_and_urls():
    assert p.core("* 【参考】月 10万円。https://a.jp/x を") == "月10万円を"
