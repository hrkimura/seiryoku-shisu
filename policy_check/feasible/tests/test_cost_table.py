import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import pytest  # noqa: E402

import cost_table as t  # noqa: E402
import select_topics as s  # noqa: E402

ROWS = [{"topic": "A", "promise": "p", "cost": "1兆円", "funding": "れ◎ 共×", "debt": "れ", "ids": "c1 c2"},
        {"topic": "A", "promise": "q", "cost": "", "funding": "", "debt": "", "ids": "c3"},
        {"topic": "B", "promise": "r", "cost": "2兆円", "funding": "共×", "debt": "", "ids": "c4"}]


def test_cells_skip_rows_without_funding():
    assert t.cells(ROWS) == [(ROWS[0], {"れ": "◎", "共": "×"}), (ROWS[2], {"共": "×"})]


def test_marks():
    assert t.marks(ROWS) == {"◎": 1, "×": 2}


def test_on_debt():
    assert t.on_debt(ROWS) == [("p", "れ")]
    assert t.on_debt([ROWS[0] | {"debt": "れ 共"}]) == [("p", "れ"), ("p", "共")]
    with pytest.raises(ValueError, match="社"):
        t.on_debt([ROWS[0] | {"debt": "れ 社"}])


def test_unassigned():
    topics = {"A": {"れ": ["c1", "c9"], "共": ["c2", "c3"]}, "B": {"共": ["c4"]}, "C": {"共": ["c8"]}}
    assert t.unassigned(ROWS, topics) == {"c9"}


def test_every_promise_is_assigned_and_the_article_has_the_counts():
    rows, topics = t.load(), s.parse((HERE / "topics.txt").read_text("utf-8"))
    chosen = {r[0] for r in s.ranked(topics) if r[1] >= s.LEAST}
    by_speed = {"最低賃金の額", "食料自給率", "再生可能エネルギーの割合", "温室効果ガスの削減率"}
    assert chosen - by_speed - {"被選挙権の年齢"} == {r["topic"] for r in rows}
    assert t.unassigned(rows, topics) == set()
    n, cells = t.marks(rows), t.cells(rows)
    debt = t.on_debt(rows)
    article = (HERE.parents[1] / "notes" / "policy00b_feasible_draft.md").read_text("utf-8")
    assert f"37通りのうち{len(debt)}です。" in article
    # 本文の「参政とれいわは全部」
    assert {p for _, p in debt} == {"参政", "れいわ", "国民", "みらい"}
    assert all((r["promise"], p) in debt for r, got in cells for p in got if p in ("参政", "れいわ"))
    assert sum(n.values()) == sum(len(m) for _, m in cells)
    assert (f"組み合わせは{sum(n.values())}通りあります。費用の額と出所の両方を書いていたのは{n['◎']}、出所だけが{n['○']}でした。"
            f"{n['△']}は党全体の方針だけで、見つからなかったのは{n['×']}です") in (HERE.parents[1] / "notes" / "policy00b_feasible_draft.md").read_text("utf-8")


WORDS = ("最低賃金|消費税|食料自給率|児童手当|子ども手当|給付金|万円.{0,8}給付|再エネ|再生可能|自然エネ|学級|被選挙|温室効果|CO2|カーボン|排出"
         "|(介護|保育|福祉).{0,40}(賃金|給料|給与|月給|処遇|賃上げ)|(農業|農林|農水).{0,12}予算")


def test_no_promise_with_a_topic_word_is_left_out():
    """題目の語を含む数字の約束は、題目に入れるか、外した理由を excluded.csv に書く。"""
    sys.path[:0] = [str(HERE.parent), str(HERE.parent / "compare")]
    from prepare import source
    texts = source()
    labels = dict(x.split() for x in (HERE.parent / "compare" / "labels.txt").read_text("utf-8").splitlines() if x.strip())
    used = {c for ps in s.parse((HERE / "topics.txt").read_text("utf-8")).values() for ids in ps.values() for c in ids}
    out = {x.split(",")[0] for x in (HERE / "excluded.csv").read_text("utf-8").splitlines()[1:]}
    found = {c for c, v in labels.items() if "G" in v and re.search(WORDS, re.sub(r"\s", "", texts[c]["sentence"]))}
    assert found - used == out
