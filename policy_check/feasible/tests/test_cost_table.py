import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import cost_table as t  # noqa: E402
import select_topics as s  # noqa: E402

ROWS = [{"topic": "A", "promise": "p", "cost": "1兆円", "funding": "れ◎ 共×", "ids": "c1 c2"},
        {"topic": "A", "promise": "q", "cost": "", "funding": "", "ids": "c3"},
        {"topic": "B", "promise": "r", "cost": "2兆円", "funding": "共×", "ids": "c4"}]


def test_markdown_skips_rows_without_funding():
    assert t.markdown(ROWS) == t.HEADER + "| p | 1兆円 | れ◎ 共× |\n| r | 2兆円 | 共× |\n"


def test_marks():
    assert t.marks(ROWS) == {"◎": 1, "×": 2}


def test_unassigned():
    topics = {"A": {"れ": ["c1", "c9"], "共": ["c2", "c3"]}, "B": {"共": ["c4"]}, "C": {"共": ["c8"]}}
    assert t.unassigned(ROWS, topics) == {"c9"}


def test_every_promise_is_assigned_and_the_article_has_the_table():
    rows, topics = t.load(), s.parse((HERE / "topics.txt").read_text("utf-8"))
    chosen = {r[0] for r in s.ranked(topics) if r[1] >= s.LEAST}
    by_speed = {"最低賃金の額", "食料自給率", "再生可能エネルギーの割合", "温室効果ガスの削減率"}
    assert chosen - by_speed - {"被選挙権の年齢"} == {r["topic"] for r in rows}
    assert t.unassigned(rows, topics) == set()
    assert t.markdown(rows) in (HERE.parents[1] / "notes" / "policy00b_feasible_draft.md").read_text("utf-8")
