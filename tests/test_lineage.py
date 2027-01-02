from datetime import date

from seiryoku.lineage import branch_of, canonicalize


def test_canonicalize_independent_labels():
    assert canonicalize("無所属") == "無所属"
    assert canonicalize("無所属(諸派系)") == "無所属"
    assert canonicalize("諸派") == "無所属"
    assert canonicalize("各派に属しない議員") == "無所属"


def test_canonicalize_strips_coalition_suffix():
    assert canonicalize("自由民主党・無所属の会") == "自由民主党"


def test_canonicalize_applies_explicit_alias():
    assert canonicalize("れいわ新選組") == "いのちの党"
    assert canonicalize("立憲民主") == "立憲民主党"


def test_canonicalize_passthrough_for_unknown_party():
    assert canonicalize("公明党") == "公明党"


def test_branch_of_separates_the_old_and_new_liberal_party_by_date():
    assert branch_of("自由党", date(2026, 12, 24)) == "自由党"
    assert branch_of("自由党", date(2026, 12, 25)) == "立憲民主党"
    assert branch_of("自由党(2026)", date(2027, 1, 10)) == "立憲民主党"
    assert branch_of("民主改革の会", date(2026, 10, 25)) == "立憲民主党"
    assert branch_of("自由民主党", date(2027, 1, 10)) == "自由民主党"
