import json
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from seiryoku import poll_v41 as v
from seiryoku import state_space_glm as glm
from seiryoku.trend import Event


def _obs(levels):
    evs = [Event(vote_date=date(2024, 1, 1 + i), level=lv, P=0.0, n=10.0, shares={"p": 0.1}, name=f"e{i}")
           for i, lv in enumerate(levels)]
    n = len(levels)
    return glm.GlmObservations(t=np.arange(n, dtype=float), level=list(levels), k=np.ones(n), n=np.full(n, 10.0),
                               y=np.full(n, 0.1), events=evs)


@pytest.fixture(autouse=True)
def _keep_the_real_notice(tmp_path, monkeypatch):
    """記事を作るテストが、本物の次回用の節を使ってしまわないようにする。"""
    monkeypatch.setattr(v, "NEXT_NOTICE_PATH", tmp_path / "next_notice.md")


def test_national_only_keeps_national_elections_by_elections_and_polls():
    o = _obs(["衆院選", "市区町村議会", "参院選", "都道府県議会補選", "衆院補選", "参院補選", "世論調査",
              "都道府県議会", "市区町村議会補選"])
    sub = v.national_only(o)
    assert sub.level == ["衆院選", "参院選", "衆院補選", "参院補選", "世論調査"]
    assert list(sub.t) == [0.0, 2.0, 4.0, 5.0, 6.0]
    assert [e.name for e in sub.events] == ["e0", "e2", "e4", "e5", "e6"]


def _row(arm, party, d, y, pred, inside=True):
    w = 0.5 if inside else 0.001
    return {"arm": arm, "party": party, "vote_date": d, "y": y, "pred": pred, "lo": pred - w, "hi": pred + w,
            "logpdf": -1.0}


def _pairs(diffs, inside41=True):
    """v4の外れを0.1に固定し、v4.1の外れを0.1+dにした行。"""
    rows = []
    for i, d in enumerate(diffs):
        rows += [_row("v4", f"p{i}", "2024", 0.5, 0.6), _row("v4.1", f"p{i}", "2024", 0.5, 0.6 + d, inside41)]
    return rows


def test_judge_adopts_when_not_clearly_worse():
    rows = _pairs([0.01, -0.01, 0.02, -0.02])
    out = v.judge(rows, rows)
    assert out["checks"] == {"online_not_worse": True, "interpolation_not_worse": True, "coverage_ok": True}
    assert out["adopt"] is True


def test_judge_rejects_when_worse_beyond_two_standard_errors():
    worse = _pairs([0.05, 0.06, 0.05, 0.06])
    fine = _pairs([0.0, 0.01, -0.01, 0.0])
    out = v.judge(worse, fine)
    assert out["checks"]["online_not_worse"] is False
    assert out["checks"]["interpolation_not_worse"] is True
    assert out["adopt"] is False
    out = v.judge(fine, worse)
    assert out["checks"]["online_not_worse"] is True
    assert out["checks"]["interpolation_not_worse"] is False


@pytest.mark.parametrize("ratio,ok", [(2.0, True), (2.5, False), (1.9, True)])
def test_judge_boundary_is_two_standard_errors(monkeypatch, ratio, ok):
    from seiryoku import local_value

    def fake_paired(rows, a, b):
        return {"a": a, "b": b, "se_diff": {"mean": ratio * 0.5, "se": 0.5}}

    monkeypatch.setattr(local_value, "paired", fake_paired)
    rows = _pairs([0.0, 0.0])
    out = v.judge(rows, rows)
    # ちょうど2SEなら不合格にしない(「超えたら」不合格)
    assert out["checks"]["online_not_worse"] is ok
    assert out["checks"]["interpolation_not_worse"] is ok


def test_judge_reports_summary_and_pairs_for_both_checks():
    rows = _pairs([0.01, -0.01, 0.02, -0.02])
    out = v.judge(rows, rows)
    for k in ("online", "interpolation"):
        assert [s["arm"] for s in out[k]["summary"]] == ["v4", "v4.1"]
        assert (out[k]["paired"]["a"], out[k]["paired"]["b"]) == ("v4.1", "v4")


def test_judge_coverage_threshold():
    rows = _pairs([0.0, 0.01, -0.01, 0.0], inside41=False)
    out = v.judge(rows, rows)
    assert out["checks"]["coverage_ok"] is False
    assert v.judge(rows, rows, min_coverage=0.0)["checks"]["coverage_ok"] is True
    ok = _pairs([0.0, 0.01, -0.01, 0.0])
    assert v.judge(ok, ok, min_coverage=1.0)["checks"]["coverage_ok"] is True


def test_alerts_lists_only_changes_beyond_error():
    result = {"tau": "2026-11-29", "parties": {
        "参政党": {"changes": [
            {"months": 1, "from": "2026-10-29", "dx": 0.25, "dx_sd": 0.05, "beyond_error": True},
            {"months": 3, "from": "2026-08-29", "dx": 0.005, "dx_sd": 0.004, "beyond_error": False}]},
        "公明党": {"changes": [
            {"months": 6, "from": "2026-05-29", "dx": -0.02, "dx_sd": 0.005, "beyond_error": True}]}}}
    assert v.alerts(result) == ["参政党: 1か月で+25.0ポイント(±10.0、2026-10-29→2026-11-29)",
                                "公明党: 6か月で-2.0ポイント(±1.0、2026-05-29→2026-11-29)"]
    result["parties"]["公明党"]["changes"][0]["beyond_error"] = False
    result["parties"]["参政党"]["changes"][0]["beyond_error"] = False
    assert v.alerts(result) == []


def test_chart_writes_a_png(tmp_path):
    s = [{"tau": f"2024-{m:02d}-28", "x": 0.05, "x_lo": 0.03, "x_hi": 0.07, "x_f": 0.05, "x_f_lo": 0.03,
          "x_f_hi": 0.07} for m in range(1, 13)]
    result = {"polls_last": "2024-12-28", "parties": {
        "a": {"x": 0.05, "series": s, "changes": [{"beyond_error": True}]},
        "b": {"x": 0.5, "series": s, "changes": []}}}
    path = v.chart(result, tmp_path / "x.png")
    assert path.exists() and path.stat().st_size > 1000


@pytest.mark.parametrize("d,h,expect", [(date(2026, 11, 29), 1, date(2026, 10, 28)),
                                        (date(2026, 3, 15), 6, date(2025, 9, 15))])
def test_months_before(d, h, expect):
    assert v._months_before(d, h) == expect


def _setup_watch(tmp_path, monkeypatch, saved, fetched, changes):
    from seiryoku.fetch import wikipedia_polls as wp

    hist = tmp_path / "poll_history.json"
    hist.write_text(json.dumps([{"firm": f, "end": e} for f, e in saved]))
    monkeypatch.setattr(wp, "HISTORY_PATH", hist)
    monkeypatch.setattr(wp, "from_json", lambda rows: [SimpleNamespace(**r) for r in rows])

    def fake_update():
        hist.write_text(json.dumps([{"firm": f, "end": e} for f, e in fetched]))
        return {"last": fetched[-1][1]}

    monkeypatch.setattr(wp, "update_history", fake_update)
    calls = {"fit": 0, "notify": []}
    monkeypatch.setattr(v, "OUT_DIR", tmp_path / "out")
    monkeypatch.setattr(v, "refit_reason", lambda: None)
    monkeypatch.setattr(v, "fit", lambda workers=None: calls.__setitem__("fit", calls["fit"] + 1))
    calls_chart = []
    monkeypatch.setattr(v, "chart", lambda r, path: calls_chart.append((r, path)) or path)
    monkeypatch.setattr(v, "notify", lambda title, body: calls["notify"].append((title, body)))
    monkeypatch.setattr(v, "STATE_PATH", tmp_path / "out" / "alert_state.json")
    calls["update"] = []

    def fake_write_update(r, moves):
        calls["update"].append((r, moves))
        return tmp_path / "d.md", tmp_path / "d.pdf"

    monkeypatch.setattr(v, "write_update", fake_write_update)
    result = {"tau": "2026-11-29", "parties": {"参政党": {"changes": changes}}}
    monkeypatch.setattr(v, "now", lambda: result)
    calls["chart"] = calls_chart
    calls["result"] = result
    return calls


def test_watch_does_nothing_without_new_polls(tmp_path, monkeypatch):
    calls = _setup_watch(tmp_path, monkeypatch, [("NHK", "2026-11-08")], [("NHK", "2026-11-08")], [])
    monkeypatch.setattr(v, "now", lambda: pytest.fail("新しい調査がないのに計算した"))
    assert v.watch() == []
    assert calls["notify"] == [] and not (tmp_path / "out").exists()


def test_watch_recomputes_and_notifies_only_changes_beyond_error(tmp_path, monkeypatch):
    moved = [{"months": 1, "from": "2026-10-29", "dx": 0.02, "dx_sd": 0.005, "beyond_error": True}]
    calls = _setup_watch(tmp_path, monkeypatch, [("NHK", "2026-11-08")],
                         [("NHK", "2026-11-08"), ("Jiji Press", "2026-11-16")], moved)
    lines = v.watch()
    assert lines == ["参政党: 1か月で+2.0ポイント(±1.0、2026-10-29→2026-11-29)"]
    saved = tmp_path / "out" / "now_2026-11-29.json"
    assert json.loads(saved.read_text()) == calls["result"]
    assert "参政党" in saved.read_text()
    assert calls["chart"] == [(calls["result"], saved.with_suffix(".png"))]
    assert calls["notify"][0][1].endswith(f"下書き: {tmp_path / 'd.pdf'}")
    assert len(calls["notify"]) == 1 and "2026-11-29" in calls["notify"][0][0]
    assert lines[0] in calls["notify"][0][1]
    assert calls["update"] == [(calls["result"], {("参政党", 1)})]
    assert calls["fit"] == 0
    # 同じ動きが続いている間は、次の調査が来ても知らせない
    calls["notify"].clear()
    from seiryoku.fetch import wikipedia_polls as wp

    wp.update_history = lambda: (wp.HISTORY_PATH.write_text(json.dumps(
        [{"firm": "NHK", "end": "2026-11-08"}, {"firm": "Jiji Press", "end": "2026-11-16"},
         {"firm": "NHK", "end": "2026-12-06"}])), {"last": "2026-12-06"})[1]
    assert v.watch() == []
    assert calls["notify"] == [] and len(calls["update"]) == 1


def test_watch_says_when_the_pdf_could_not_be_made(tmp_path, monkeypatch):
    moved = [{"months": 3, "from": "2026-08-28", "dx": -0.02, "dx_sd": 0.005, "beyond_error": True}]
    calls = _setup_watch(tmp_path, monkeypatch, [], [("NHK", "2026-11-08")], moved)
    monkeypatch.setattr(v, "write_update", lambda r, moves: (tmp_path / "d.md", None))
    v.watch()
    assert calls["notify"][0][1].endswith(f"下書き: {tmp_path / 'd.md'}(PDFは作れなかった)")


def test_watch_quiet_when_nothing_moved_and_refits_when_v3_was_refitted(tmp_path, monkeypatch):
    still = [{"months": 1, "from": "2026-10-29", "dx": 0.001, "dx_sd": 0.005, "beyond_error": False}]
    calls = _setup_watch(tmp_path, monkeypatch, [], [("NHK", "2026-11-08")], still)
    monkeypatch.setattr(v, "refit_reason", lambda: "v3のパラメータが推定し直された")
    assert v.watch() == []
    assert calls["notify"] == [] and calls["fit"] == 1


def test_refit_reason(tmp_path, monkeypatch):
    from seiryoku import state_space_glm as glm_

    monkeypatch.setattr(v, "PARAMS_PATH", tmp_path / "p.json")
    monkeypatch.setattr(glm_, "load_params", lambda path: ({}, {"estimated_at": "2026-10-31"}, {}))
    assert v.refit_reason() == "保存済みのv4.1のパラメータがない"
    meta = {"base_estimated_at": "2026-10-31", "method_changes": v.sp.method_changes_meta()}
    (tmp_path / "p.json").write_text(json.dumps({"meta": meta}))
    assert v.refit_reason() is None
    (tmp_path / "p.json").write_text(json.dumps({"meta": {"base_estimated_at": "2026-10-31"}}))
    assert v.refit_reason() == "調査方式の切り替えの表が変わった"
    (tmp_path / "p.json").write_text(json.dumps({"meta": {"base_estimated_at": "2026-02-28"}}))
    assert "2026-10-31" in v.refit_reason()


def test_window_has_national_excludes_the_start_and_includes_the_end():
    d = {date(2025, 7, 20)}
    assert v.window_has_national(date(2025, 4, 30), date(2025, 7, 31), d)
    assert v.window_has_national(date(2025, 4, 20), date(2025, 7, 20), d)
    assert not v.window_has_national(date(2025, 7, 20), date(2025, 10, 20), d)
    assert not v.window_has_national(date(2025, 1, 31), date(2025, 6, 30), d)


def test_judge_realtime_applies_holm_per_month_and_horizon():
    def c(h, z, frm="2025-03-31"):
        return {"months": h, "from": frm, "dz": z * 0.1, "dz_sd": 0.1}

    rows = {"2025-06-30": {"参政党": [c(1, 3.0, "2025-05-31"), c(3, 2.2)], "自民": [c(1, 0.5, "2025-05-31"), c(3, 0.1)],
                           "立憲": [c(1, -2.9, "2025-05-31"), c(3, 0.0)]},
            "2025-08-31": {"参政党": [c(3, 5.0, "2025-05-31")]}}
    hits = v.judge_realtime(rows, {date(2025, 7, 20)})
    got = [(h["tau"], h["party"], h["months"], h["election"]) for h in hits]
    # 6月の3か月は、3党でHolmにかけると2.2SDでは誤差を超えない(p≈0.028 > 0.05/3)
    assert got == [("2025-06-30", "参政党", 1, False), ("2025-06-30", "立憲", 1, False),
                   ("2025-08-31", "参政党", 3, True)]
    assert hits[0]["dz"] == pytest.approx(0.3) and hits[0]["from"] == "2025-05-31"


def test_judge_realtime_treats_zero_sd_as_not_moved():
    rows = {"2025-06-30": {"p": [{"months": 1, "from": "2025-05-31", "dz": 1.0, "dz_sd": 0.0}]}}
    assert v.judge_realtime(rows, set()) == []


def test_judge_realtime_separates_horizons_and_uses_two_sided_p():
    # 1党だけなら2.1SD(両側p≈0.036)は誤差を超える。期間をまとめて2つでHolmにかけると超えない
    rows = {"2025-06-30": {"p": [{"months": 1, "from": "2025-05-31", "dz": 0.21, "dz_sd": 0.1},
                                 {"months": 3, "from": "2025-03-31", "dz": 0.21, "dz_sd": 0.1}]}}
    assert [h["months"] for h in v.judge_realtime(rows, set())] == [1, 3]
    # 両側p≈0.0455で、0.05をわずかに下回る
    rows = {"2025-06-30": {"p": [{"months": 1, "from": "2025-05-31", "dz": 0.2, "dz_sd": 0.1}]}}
    assert len(v.judge_realtime(rows, set())) == 1


def test_detection_months_keeps_only_moves_without_elections_once_each():
    rt = {"hits": [{"party": "a", "tau": "2025-06-30", "election": False},
                   {"party": "a", "tau": "2025-06-30", "election": False},
                   {"party": "a", "tau": "2025-04-30", "election": False},
                   {"party": "a", "tau": "2025-08-31", "election": True},
                   {"party": "b", "tau": "2025-08-31", "election": True}]}
    assert v.detection_months(rt) == {"a": ["2025-04-30", "2025-06-30"]}


def test_history_chart_writes_a_png(tmp_path):
    s = [{"tau": f"2024-{m:02d}-28", "x": 0.05, "x_lo": 0.03, "x_hi": 0.07} for m in range(1, 13)]
    result = {"parties": {"a": {"x": 0.05, "series": s}, "b": {"x": 0.5, "series": s}, "c": {"x": 0.1, "series": s}}}
    rt = {"hits": [{"party": "a", "tau": "2024-06-28", "election": False}]}
    path = v.history_chart(result, rt, [date(2024, 7, 7), date(2020, 1, 1)], tmp_path / "h.png", since="2024-01-01")
    assert path.exists() and path.stat().st_size > 1000


def test_party_colors_are_fixed_per_party_and_survive_exclusion():
    all_ = v.party_colors(list(v.PARTY_ORDER))
    some = v.party_colors(["参政党", "日本維新の会"])
    assert some == {"参政党": all_["参政党"], "日本維新の会": all_["日本維新の会"]}
    assert all_["自由民主党"] == v.PALETTE[0] and all_["いのちの党"] == v.PALETTE[7]
    assert len(set(all_.values())) == 8
    assert v.party_colors(["新党B", "新党A"]) == {"新党B": "#666666", "新党A": "#666666"}


def test_spread_labels_keeps_order_and_minimum_gap():
    ys = [7.0, 6.2, 0.6, 5.3, 6.9]
    out = v.spread_labels(ys, 1.0)
    assert out[2] == 0.6 and out[3] == 5.3
    assert out[1] == pytest.approx(6.3) and out[4] == pytest.approx(7.3) and out[0] == pytest.approx(8.3)
    srt = sorted(out)
    assert all(b - a >= 1.0 - 1e-9 for a, b in zip(srt, srt[1:]))
    assert v.spread_labels([1.0, 5.0], 1.0) == [1.0, 5.0]


def test_overlay_chart_writes_a_png_with_exclusion(tmp_path):
    s = [{"tau": f"2024-{m:02d}-28", "x": 0.05 * m / 12} for m in range(1, 13)]
    result = {"parties": {"自由民主党": {"x": 0.6, "series": s}, "参政党": {"x": 0.04, "series": s}}}
    for ex, log in (((), False), (("自由民主党",), True)):
        path = v.overlay_chart(result, tmp_path / f"o{len(ex)}.png", [date(2024, 7, 7)], exclude=ex,
                               since="2024-01-01", log=log)
        assert path.exists() and path.stat().st_size > 1000


def test_spread_labels_moves_the_second_lowest_too():
    assert v.spread_labels([1.5, 1.0], 1.0) == [2.0, 1.0]


def _res(**moves):
    """moves: 党 -> (dx, beyond) の組の列"""
    return {"tau": "2026-11-29", "parties": {
        p: {"x": 0.05, "x_lo": 0.03, "x_hi": 0.08, "z": -2.9, "z_se": 0.25,
            "changes": [{"months": 3, "from": "2026-08-28", "dx": dx, "dx_sd": 0.004, "beyond_error": b}
                        for dx, b in cs]} for p, cs in moves.items()}}


def test_moving_and_new_moves_track_party_and_direction(tmp_path):
    st = tmp_path / "s" / "state.json"
    r1 = _res(参政党=[(0.02, True), (0.01, False)], 公明党=[(-0.01, False)])
    assert v.moving(r1) == {("参政党", 1)}
    assert v.new_moves(r1, st) == {("参政党", 1)}
    assert json.loads(st.read_text()) == {"tau": "2026-11-29", "moving": [["参政党", 1]]}
    assert v.new_moves(r1, st) == set()
    # 向きが変わったら新しい動き
    r2 = _res(参政党=[(-0.02, True)], 公明党=[(-0.02, True)])
    assert v.new_moves(r2, st) == {("参政党", -1), ("公明党", -1)}
    # いったん誤差の範囲に戻ってから再び超えたら、また知らせる
    assert v.new_moves(_res(参政党=[(0.0, False)]), st) == set()
    assert v.new_moves(r2, st) == {("参政党", -1), ("公明党", -1)}


def test_update_markdown_lists_only_new_moves_and_all_values():
    r = _res(参政党=[(0.012, True)], 公明党=[(-0.02, True)], 自由民主党=[(0.0, False)])
    r["parties"]["自由民主党"]["x"] = 0.65
    md = v.update_markdown(r, {("参政党", 1)}, None)
    assert md.startswith("# 参政の党勢が誤差を超えて動きました(党勢指数v4.1、2026年11月29日まで)\n")
    assert "- 参政: 3か月(8月28日から)で+1.2ポイント(誤差は±0.8)" in md
    assert "- 公明: 3か月" not in md
    assert "紹介記事(【紹介記事のURL】)" in md
    vals = [ln for ln in md.splitlines() if ln.startswith("- ") and "%(" in ln]
    assert vals[0].startswith("- 自民: 65.0%(3.0〜8.0%)") and len(vals) == 3
    md2 = v.update_markdown(r, {("公明党", -1), ("参政党", 1)}, "https://note.com/x")
    assert md2.startswith("# 参政・公明の党勢")
    assert "[紹介記事](https://note.com/x)" in md2
    assert "- 公明: 3か月(8月28日から)で-2.0ポイント" in md2
    assert "v41_no_ldp" not in md2
    for h in ("## 著作権について", "## AI活用について", "images/v41_all.png", "images/v41_bands.png"):
        assert h in md2


def test_md_to_tex_converts_headings_lists_figures_and_links():
    md = "\n".join(["# 題 50%", "", "本文の[リンク](https://a.b/c_d)。", "- 項目1", "- 項目2", "後", "## 節",
                     "![](images/x.png)", "*図1 説明&*", "- 最後の項目"])
    tex = v.md_to_tex(md)
    assert r"\title{題 50\%}" in tex
    assert r"本文の\href{https://a.b/c_d}{リンク}。" in tex
    assert "\\begin{itemize}[nosep]\n\\item 項目1\n\\item 項目2\n\\end{itemize}\n後" in tex
    assert r"\section*{節}" in tex
    assert r"\includegraphics[width=\textwidth]{images/x.png}" in tex
    assert r"\caption*{図1 説明\&}" in tex
    assert "*図1" not in tex
    assert tex.rstrip().endswith("\\item 最後の項目\n\\end{itemize}\n\\end{document}")


def test_chart_hits_adds_current_moves_to_latest_realtime(tmp_path):
    r = _res(参政党=[(0.02, True), (0.01, False)], 公明党=[(-0.01, False)], 自由民主党=[(0.03, True)])
    r["parties"]["自由民主党"]["changes"][0]["from"] = "2026-06-30"
    assert v.chart_hits(r, [date(2026, 7, 20)], tmp_path) == {"hits": [
        {"party": "参政党", "tau": "2026-11-29", "election": False},
        {"party": "自由民主党", "tau": "2026-11-29", "election": True}]}
    old = {"party": "a", "tau": "2025-01-31", "election": False}
    new = {"party": "b", "tau": "2025-06-30", "election": False}
    (tmp_path / "realtime_2025-12-05.json").write_text(json.dumps({"hits": [old]}))
    (tmp_path / "realtime_2026-01-05.json").write_text(json.dumps({"hits": [old]}))
    (tmp_path / "realtime_2026-12-05.json").write_text(json.dumps({"hits": [new]}))
    (tmp_path / "now_2026-12-14.json").write_text(json.dumps({"hits": [old]}))
    hits = v.chart_hits(r, [], tmp_path)["hits"]
    assert hits[0] == new and len(hits) == 3
    assert v.detection_months(v.chart_hits(r, [date(2026, 7, 20)], tmp_path)) == {
        "b": ["2025-06-30"], "参政党": ["2026-11-29"]}


def test_build_pdf_and_write_update(tmp_path, monkeypatch):
    import shutil

    if shutil.which("lualatex") is None:
        pytest.skip("lualatexがない")
    s = [{"tau": f"2024-{m:02d}-28", "x": 0.05, "x_lo": 0.03, "x_hi": 0.07} for m in range(1, 13)]
    r = _res(参政党=[(0.012, True)], 自由民主党=[(0.0, False)])
    for p in r["parties"].values():
        p["series"] = s
    monkeypatch.setattr(v, "INTRO_URL_PATH", tmp_path / "none.txt")
    monkeypatch.setattr(v, "OUT_DIR", tmp_path / "rt")
    md, pdf = v.write_update(r, {("参政党", 1)}, out_dir=tmp_path / "u", elections=[date(2024, 7, 7)])
    assert md.exists() and (tmp_path / "u" / "v41_update_draft_for_note.md").exists()
    assert pdf is not None and pdf.exists()
    for f in ("v41_all.png", "v41_bands.png", "v41_rank.png"):
        assert (tmp_path / "u" / "images" / f).exists()
    (tmp_path / "u" / "bad.md").write_text("# 題\n本文 \\ と %\n")
    good = v.build_pdf(tmp_path / "u" / "bad.md")
    assert good is not None and good.exists()
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    assert v.build_pdf(tmp_path / "u" / "bad.md") is None


def test_tex_inline_escapes_special_characters():
    assert v._tex_inline(r"a\b 5% A&B #1 x_y") == r"a\textbackslash{}b 5\% A\&B \#1 x\_y"


def test_md_to_tex_subsection_is_not_a_section():
    tex = v.md_to_tex("\n".join(["# 題", "### 小見出し", "## 節"]))
    assert r"\subsection*{小見出し}" in tex
    assert r"\section*{節}" in tex
    assert "###" not in tex and r"\section*{# 小見出し}" not in tex


def test_md_to_tex_exact_output():
    md = "\n".join(["# 題", "最初の行", "- a", "", "## 節", "![](images/x.png)", "*図1 説明*", "後",
                    "![](images/y.png)"])
    expect = "\n".join([
        r"\documentclass[a4paper,11pt]{ltjsarticle}",
        r"\usepackage{geometry,enumitem,graphicx,float,caption,hyperref}", r"\geometry{margin=25mm}",
        r"\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=black}", r"\title{題}\author{}\date{}",
        r"\begin{document}", r"\maketitle", "", "最初の行", r"\begin{itemize}[nosep]", r"\item a",
        r"\end{itemize}", "", r"\section*{節}", r"\begin{figure}[H]\centering",
        r"\includegraphics[width=\textwidth]{images/x.png}", r"\caption*{図1 説明}", r"\end{figure}", "後",
        r"\begin{figure}[H]\centering", r"\includegraphics[width=\textwidth]{images/y.png}", r"\caption*{}",
        r"\end{figure}", r"\end{document}"]) + "\n"
    assert v.md_to_tex(md) == expect


def test_update_markdown_full_text_is_stable():
    r = _res(参政党=[(0.25, True), (0.1, False)], 自由民主党=[(0.0, False)])
    r["parties"]["自由民主党"].update(x=0.65, x_lo=0.475, x_hi=0.795, z=0.62, z_se=0.3)
    r["parties"]["参政党"].update(x=0.038, x_lo=0.3, x_hi=0.06, z=-3.2, z_se=0.25)
    md = v.update_markdown(r, {("参政党", 1)}, "https://note.com/x")
    assert md.splitlines()[:23] == [
        "# 参政の党勢が誤差を超えて動きました(党勢指数v4.1、2026年11月29日まで)", "",
        "各社の世論調査と国政選挙から推定する党勢指数v4.1で、2026年11月29日までの調査により、次の変化が誤差"
        "(±2SD)を超えました。v4.1の作りと過去の推移は、[紹介記事](https://note.com/x)にまとめています。", "",
        "- 参政: 3か月(8月28日から)で+25.0ポイント(誤差は±0.8)", "",
        "値は、推定された衆院の議席の割合です。8党を同時に見ているので、多重比較の補正をかけています。", "",
        "## 各党の現在の値", "", "2026年11月29日までの調査による、各党の推定された衆院の議席の割合です。括弧内は±2SDの範囲です。", "",
        "- 自民: 65.0%(47.5〜79.5%)", "- 参政: 3.8%(30.0〜6.0%)", "",
        "図1の右の列は、誤差を考慮して党を群に分けたものです。同じ群の党どうしの順位は誤差の範囲で、"
        "区別できません。2つの群に入っている党は、どちらの群の党とも区別できないことを表します。"
        "全ての2党の組を同時に比べるので、多重比較の補正をかけています。", "",
        "![](images/v41_rank.png)",
        "*図1 各党の現在の値(推定された衆院の議席の割合、%、対数目盛り)。線は±2SD。右の列は群で、縦線で結んだ党"
        "どうしは誤差の範囲で区別できない。誤差の線が離れていても、多重比較の補正のため区別できないことがある。*", "",
        "## 推移", "", "![](images/v41_all.png)"]
    assert md.splitlines()[23:26] == ["*図2 全党の推移(推定された衆院の議席の割合、%、対数目盛り)。破線は国政選挙、下の帯は首相の在任期間。*", "",
                                      "![](images/v41_bands.png)"]
    assert "*図3 党ごとの推移と±2SDの帯。破線は国政選挙。*" in md
    assert md.endswith("計算結果をひな形に入れて自動で作ったものです。\n")
    assert "紹介記事(【紹介記事のURL】)" in v.update_markdown(r, {("参政党", 1)}, None)


def test_update_markdown_orders_unknown_parties_last_and_keeps_their_names():
    r = _res(新党X=[(0.02, True)], 公明党=[(0.02, True)])
    md = v.update_markdown(r, {("新党X", 1), ("公明党", 1)}, None)
    assert md.startswith("# 公明・新党Xの党勢")
    assert "- 新党X: 3か月" in md and "- 新党X: 5.0%" in md


def test_write_update_paths_charts_and_intro_url(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(v, "overlay_chart", lambda r, path, el, exclude=(), log=False: calls.append(
        ("overlay", path.name, el, exclude, log)))
    monkeypatch.setattr(v, "history_chart", lambda r, rt, el, path: calls.append(("bands", path.name, el, rt)))
    monkeypatch.setattr(v, "rank_chart", lambda r, path: calls.append(("rank", path.name)))
    monkeypatch.setattr(v, "national_dates", lambda: [date(2025, 7, 20)])
    monkeypatch.setattr(v, "build_pdf", lambda md: md.with_suffix(".pdf"))
    monkeypatch.setattr(v, "UPDATES_DIR", tmp_path / "updates")
    url = tmp_path / "url.txt"
    url.write_text("https://note.com/intro\n")
    monkeypatch.setattr(v, "INTRO_URL_PATH", url)
    monkeypatch.setattr(v, "OUT_DIR", tmp_path / "rt")
    r = _res(参政党=[(0.02, True)])
    md, pdf = v.write_update(r, {("参政党", 1)})
    assert md == tmp_path / "updates" / "2026-11-29" / "v41_update_draft.md"
    assert pdf == md.with_suffix(".pdf")
    assert (md.parent / "images").is_dir() and md.with_name("v41_update_draft_for_note.md").exists()
    assert "[紹介記事](https://note.com/intro)" in md.read_text(encoding="utf-8")
    el = [date(2025, 7, 20)]
    assert calls == [("overlay", "v41_all.png", el, (), True), ("rank", "v41_rank.png"),
                     ("bands", "v41_bands.png", el,
                      {"hits": [{"party": "参政党", "tau": "2026-11-29", "election": False}]})]
    # 2回目(同じ日付のフォルダがある)でも失敗しない
    v.write_update(r, {("参政党", 1)})
    url.write_text("\n")
    md, _ = v.write_update(r, {("参政党", 1)})
    assert "【紹介記事のURL】" in md.read_text(encoding="utf-8")


def _ranked(**zs):
    """zs: 党 -> (z, z_se)"""
    return {"parties": {p: {"z": z, "z_se": se} for p, (z, se) in zs.items()}}


def test_rank_groups_overlap_when_a_party_is_between_two_groups():
    # A-B・B-Cは差/SD=1.77で区別できず、A-Cは3.5で区別できる
    r = _ranked(A=(0.0, 0.2), B=(-0.5, 0.2), C=(-1.0, 0.2), D=(-3.0, 0.2))
    assert v.rank_groups(r) == [["A", "B"], ["B", "C"], ["D"]]


def test_rank_groups_orders_by_z_and_merges_indistinct_parties():
    r = _ranked(C=(-2.0, 0.5), A=(1.0, 0.5), B=(0.9, 0.5))
    assert v.rank_groups(r) == [["A", "B"], ["C"]]
    assert v.rank_groups(_ranked(A=(1.0, 0.0), B=(1.0, 0.0))) == [["A", "B"]]
    assert v.rank_groups(_ranked(A=(1.0, 0.0), B=(0.0, 0.0))) == [["A", "B"]]


def test_rank_groups_uses_holm_not_unadjusted_tests():
    # A-Bは差/SD=2.2(p=0.028)で単独なら有意だが、3組のHolmでは最初の閾値0.05/3を超える。
    # Cは誤差が大きく、どちらとも区別できない
    sd = 0.1 / 2 ** 0.5
    r = _ranked(A=(0.22, sd), B=(0.0, sd), C=(-5.0, 3.0))
    assert v.rank_groups(r) == [["A", "B", "C"]]
    assert v.rank_groups(r, alpha=0.1) == [["A", "C"], ["B", "C"]]


def test_rank_group_lines_names_and_explains_overlap():
    r = _ranked(自由民主党=(0.0, 0.2), 参政党=(-0.5, 0.2), 公明党=(-1.0, 0.2))
    assert v.rank_group_lines(r) == ["- 第1群: 自民・参政", "- 第2群: 参政・公明", "",
                                     "複数の群に入っている党は、どちらの群の党とも区別できないことを表します。"]
    assert v.rank_group_lines(_ranked(新党X=(0.0, 0.2), 公明党=(-3.0, 0.2))) == ["- 第1群: 新党X", "- 第2群: 公明"]



def _http_error(status):
    import requests

    resp = requests.Response()
    resp.status_code = status
    return requests.exceptions.HTTPError(f"{status}", response=resp)


def test_tolerate_rate_limit_within_grace_only():
    from seiryoku.poll_v41 import RATE_LIMIT_GRACE_SECONDS, tolerate_rate_limit

    g = RATE_LIMIT_GRACE_SECONDS
    assert tolerate_rate_limit(_http_error(429), 0.0, g - 1)
    assert tolerate_rate_limit(_http_error(503), 0.0, g - 1)
    assert not tolerate_rate_limit(_http_error(429), 0.0, g)
    assert not tolerate_rate_limit(_http_error(429), None, 1.0)
    assert not tolerate_rate_limit(_http_error(404), 0.0, 1.0)
    assert not tolerate_rate_limit(RuntimeError("x"), 0.0, 1.0)


def test_watch_skips_rate_limit_only_within_grace(monkeypatch, tmp_path):
    import os
    import time

    import pytest

    from seiryoku import poll_v41
    from seiryoku.fetch import wikipedia_polls as wp

    hist = tmp_path / "poll_history.json"
    hist.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(wp, "HISTORY_PATH", hist)

    def boom(*a, **kw):
        raise _http_error(429)

    monkeypatch.setattr(wp, "update_history", boom)
    assert poll_v41.watch() == []

    old = time.time() - poll_v41.RATE_LIMIT_GRACE_SECONDS - 60
    os.utime(hist, (old, old))
    with pytest.raises(Exception):
        poll_v41.watch()


def test_fit_saves_params_that_do_not_ask_for_another_refit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(v, "PARAMS_PATH", tmp_path / "p.json")
    monkeypatch.setattr(v, "load_inputs", lambda: ({}, {}, {}, [SimpleNamespace(end="2026-12-20")], {}))
    monkeypatch.setattr(v.sp, "fit_all", lambda *a, **k: {"x": {}})
    monkeypatch.setattr(v.glm, "load_params", lambda path: ({}, {"estimated_at": "2026-10-31"}, {}))
    body = v.fit()
    assert body["meta"]["polls_last"] == "2026-12-20" and json.loads(v.PARAMS_PATH.read_text()) == body
    assert v.refit_reason() is None


def test_update_markdown_puts_the_notice_before_the_reading_notes():
    r = _res(参政党=[(0.02, True)])
    plain = v.update_markdown(r, {("参政党", 1)}, None)
    md = v.update_markdown(r, {("参政党", 1)}, None, "## 改訂\n\n本文\n")
    assert md == plain.replace("## 読み方の注意", "## 改訂\n\n本文\n\n## 読み方の注意")
    assert v.update_markdown(r, {("参政党", 1)}, None, " \n") == plain


def test_write_update_uses_the_notice_in_one_article_only(tmp_path, monkeypatch):
    for name in ("overlay_chart", "history_chart", "rank_chart"):
        monkeypatch.setattr(v, name, lambda *a, **k: None)
    monkeypatch.setattr(v, "build_pdf", lambda md: None)
    monkeypatch.setattr(v, "INTRO_URL_PATH", tmp_path / "none.txt")
    monkeypatch.setattr(v, "OUT_DIR", tmp_path / "rt")
    v.NEXT_NOTICE_PATH.write_text("## 改訂\n\n本文\n", encoding="utf-8")
    r, moves = _res(参政党=[(0.02, True)]), {("参政党", 1)}

    def text(folder):
        md, _ = v.write_update(r, moves, out_dir=tmp_path / folder, elections=[])
        return md.read_text(encoding="utf-8")

    assert "## 改訂" in text("first") and not v.NEXT_NOTICE_PATH.exists()
    assert "## 改訂" in text("first")  # 同じ記事の作り直しでは残る
    assert "## 改訂" not in text("second")
