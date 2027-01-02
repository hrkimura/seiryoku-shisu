"""党勢指数v4.1: v4から地方選挙(地方議会と地方議会の補選)を外し、国政選挙(通常選挙と国政の補選)と
各社の世論調査だけで、衆院の議席占有率の尺度の党勢を推定する。

2026-11-15の検証で、世論調査があれば地方選挙は国政選挙の予測も補間も良くしなかった。v4.1は、
英語版Wikipediaの支持率の表が更新されるたびに回し、誤差を超えて動いた党を知らせるための版である。
選挙の部分のパラメータ(状態の分散q_xなど)はv3の保存済みの値をそのまま使い、世論調査の部分の
パラメータだけを、地方選挙を外した観測で推定し直す。採用の基準は notes/v41_plan.md。
"""
from __future__ import annotations

import json
import math
from datetime import date
from pathlib import Path

import numpy as np

from . import state_space as ss
from . import state_space_glm as glm
from . import state_space_poll as sp
from .by_elections import NATIONAL_BY_LEVELS
from .charts import draw_pm_band

KEEP_LEVELS = frozenset(ss.NATIONAL_LEVELS) | frozenset(NATIONAL_BY_LEVELS) | {sp.POLL}
ROOT = Path(__file__).resolve().parents[2]
PARAMS_PATH = ROOT / "data" / "trend_glm_poll_params_v41.json"
OUT_DIR = ROOT / "output" / "trend" / "v41"
OOS_PATH = OUT_DIR / "out_of_sample_params_v41.json"
V4_OOS_PATH = ROOT / "output" / "trend" / "poll" / "out_of_sample_params.json"
HORIZONS = (1, 3, 6)


def national_only(obs: glm.GlmObservations) -> glm.GlmObservations:
    return glm._subset(obs, np.array([lv in KEEP_LEVELS for lv in obs.level]))


def load_inputs():
    """v4と同じ入力のうち、選挙の観測だけを国政に絞ったもの。戻り値は(国政の観測, v4の観測, v3のパラメータ, 世論調査, 各党の始まり)。"""
    obs, base, polls, first = sp.load_inputs()
    return {p: national_only(o) for p, o in obs.items()}, obs, base, polls, first


def fit(workers: int | None = None) -> dict:
    nat, _, base, polls, first = load_inputs()
    checkpoint = PARAMS_PATH.with_suffix(".partial.json")
    fitted = sp.fit_all(nat, base, polls, first, workers=workers, checkpoint=checkpoint)
    _, base_meta, _ = glm.load_params(glm.PARAMS_PATH)
    body = {"meta": {"polls_last": polls[-1].end, "estimated_at": date.today().isoformat(),
                     "base_estimated_at": base_meta.get("estimated_at"),
                     "method_changes": sp.method_changes_meta()}, "parties": fitted}
    PARAMS_PATH.write_text(json.dumps(body, ensure_ascii=False, indent=1))
    checkpoint.unlink(missing_ok=True)
    return body


def _oos_params(base: dict, path: Path) -> dict:
    rows = json.loads(path.read_text())
    return {k: sp._params_from_row(base[k.split("|")[1]], v) for k, v in rows.items()}


def online_rows(nat: dict, full: dict, base: dict, v4_params: dict, v41_params: dict, polls, first,
                workers: int | None = None) -> list[dict]:
    """各国政選挙を投票日の前日までのデータで予測する。v4は地方選挙をすべて(遅れなし)、v4.1は国政と
    世論調査だけを使う。パラメータの鍵は「投票日|党」。"""
    from concurrent.futures import ProcessPoolExecutor

    jobs, arms = [], []
    for party, o in full.items():
        merged = {"v4": sp.with_polls(o, sp.poll_events(polls, party, first[party])),
                  "v4.1": sp.with_polls(nat[party], sp.poll_events(polls, party, first[party]))}
        for i in [i for i, lv in enumerate(o.level) if lv in ss.NATIONAL_LEVELS][1:]:
            d, level = o.events[i].vote_date, o.level[i]
            key = f"{d.isoformat()}|{party}"
            for arm, params in (("v4", v4_params.get(key)), ("v4.1", v41_params.get(key))):
                if params is None:
                    continue
                src = merged[arm]
                keep = np.array([e.vote_date < d for e in src.events])
                jobs.append((party, d, level, i, glm._subset(src, keep), params, o.k[i], o.n[i]))
                arms.append(arm)
    with ProcessPoolExecutor(workers) as ex:
        return [{"arm": a, **r} for a, r in zip(arms, ex.map(sp._predict_job, jobs, chunksize=2))]


def interpolation_rows(full: dict, v4_params: dict, v41_params: dict, polls, first,
                       workers: int | None = None) -> list[dict]:
    """国政選挙を1つずつ除き、残りの全期間で平滑化して当てる。パラメータは全期間の値。"""
    from concurrent.futures import ProcessPoolExecutor

    from . import local_value as lv

    local = lv._local_levels()
    jobs = []
    for party, o in full.items():
        if party not in v4_params or party not in v41_params:
            continue
        merged = sp.with_polls(o, sp.poll_events(polls, party, first[party]))
        for _, j in lv._national_pairs(o, merged):
            jobs += [("v4", party, merged, v4_params[party], j, True, local),
                     ("v4.1", party, merged, v41_params[party], j, False, local)]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(lv._interp_job, jobs, chunksize=2))


def judge(online: list[dict], interp: list[dict], min_coverage: float = 0.85) -> dict:
    """notes/v41_plan.mdの採用の基準。二乗誤差の差(v4.1−v4)が正の向きに標準誤差の2倍を超えたら不合格。"""
    from .local_value import paired, summarize

    p_on, p_in = paired(online, "v4.1", "v4"), paired(interp, "v4.1", "v4")
    cov = next(s["coverage"] for s in summarize(online) if s["arm"] == "v4.1")

    def not_worse(p):
        d = p["se_diff"]
        return not d["mean"] > 2 * d["se"]

    checks = {"online_not_worse": not_worse(p_on), "interpolation_not_worse": not_worse(p_in),
              "coverage_ok": cov >= min_coverage}
    return {"online": {"summary": summarize(online), "paired": p_on},
            "interpolation": {"summary": summarize(interp), "paired": p_in},
            "checks": checks, "adopt": all(checks.values())}


def validate(workers: int | None = None) -> Path:
    nat, full, base, polls, first = load_inputs()
    dates = sp.national_dates(full)
    keys = {f"{d.isoformat()}|{p}" for p, ds in dates.items() for d in ds}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = sp.fit_out_of_sample(nat, base, polls, first, OOS_PATH, workers=workers)
    v41_oos = {k: v for k, v in _oos_params(base, OOS_PATH).items() if k in keys}
    v4_oos = {k: v for k, v in _oos_params(base, V4_OOS_PATH).items() if k in keys}
    online = online_rows(nat, full, base, v4_oos, v41_oos, polls, first, workers)
    v4_full = sp.load_poll_params(base)
    v41_full = sp.load_poll_params(base, PARAMS_PATH)
    interp = interpolation_rows(full, v4_full, v41_full, polls, first, workers)
    out = {**judge(online, interp), "n_oos_fits": len(rows), "online_rows": online, "interpolation_rows": interp}
    path = OUT_DIR / f"validation_{date.today().isoformat()}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return path


def _months_before(d: date, months: int) -> date:
    return sp._months_before(d, months)


def now(tau: date | None = None) -> dict:
    """世論調査の最新の日(tau)までの党勢。series は月末ごとの平滑化の値(x)と、その時点までの
    データだけによる値(x_f)。changes は tau から HORIZONS か月前までの変化で、期間ごとに全党を
    Holm法にかけて誤差を超えるかを判定する。"""
    from .trend import month_ends

    nat, _, base, polls, first = load_inputs()
    tau = tau or date.fromisoformat(max(p.end for p in polls))
    polls = [p for p in polls if date.fromisoformat(p.end) <= tau]
    params = sp.load_poll_params(base, PARAMS_PATH)
    out = {"tau": tau.isoformat(), "model": "v4.1", "polls_last": polls[-1].end, "parties": {}}
    changes_by_party = {}
    for party, pp in params.items():
        obs = sp.with_polls(nat[party], sp.poll_events(polls, party, first[party]))
        ends = [m for m in month_ends((2019, 1), (tau.year, tau.month)) if first[party] <= m < tau] + [tau]
        times = [ss._t(m) for m in ends]
        series = []
        for m_end, (m, C), (zf, sf) in zip(ends, glm.smooth(obs, pp, times), glm.filtered_series(obs, pp, ends)):
            g = pp.national_vector(len(m))
            z, se = float(g @ m), math.sqrt(max(float(g @ C @ g), 0.0))
            series.append({"tau": m_end.isoformat(), "x": glm._expit(z), "x_lo": glm._expit(z - 2 * se),
                           "x_hi": glm._expit(z + 2 * se), "x_f": glm._expit(zf),
                           "x_f_lo": glm._expit(zf - 2 * sf), "x_f_hi": glm._expit(zf + 2 * sf)})
        nc = glm.nowcast(obs, pp, tau)
        changes = []
        for h in HORIZONS:
            t0 = _months_before(tau, h)
            if t0 < first[party]:
                continue
            dz, sd = glm.change_posterior(obs, pp, ss._t(t0), ss._t(tau))
            x0, xm = glm._expit(nc.z - dz), glm._expit(nc.z - dz / 2)
            changes.append({"months": h, "from": t0.isoformat(), "dz": dz, "dz_sd": sd, "dx": nc.x - x0,
                            "dx_sd": sd * xm * (1 - xm), "beyond_error": abs(dz) > 2 * sd})
        changes_by_party[party] = changes
        out["parties"][party] = {"x": nc.x, "x_lo": nc.x_lo, "x_hi": nc.x_hi, "z": nc.z, "z_se": nc.z_se,
                                 "changes": changes, "series": series}
    glm.judge_changes(changes_by_party)
    return out


def rank_groups(result: dict, alpha: float = 0.05) -> list[list[str]]:
    """誤差を考慮した序列。全ての2党の組で、logitの差が誤差を超えるかをまとめてHolm法で判定し、
    どの2党も区別できない党の集まりのうち極大のものを、上位から並べて返す。群は重なりうる(ある党が
    上の群とも下の群とも区別できない場合)。党ごとのモデルは別々に推定していて党の間の共分散が無いので、
    推定は独立とみなす。同じ調査の回答者を分け合う支持率は実際には負に相関し、その分だけ差の誤差を
    小さく見積もる向きになる。"""
    from itertools import combinations

    from scipy.stats import norm

    ps = sorted(result["parties"], key=lambda q: -result["parties"][q]["z"])
    pairs = list(combinations(range(len(ps)), 2))
    pv = []
    for i, j in pairs:
        a, b = result["parties"][ps[i]], result["parties"][ps[j]]
        sd = math.hypot(a["z_se"], b["z_se"])
        pv.append(2 * norm.sf(abs(a["z"] - b["z"]) / sd) if sd > 0 else 1.0)
    apart = {pair for pair, sig in zip(pairs, glm.holm_significant(pv, alpha)) if sig}
    cliques = []
    for mask in range(1, 1 << len(ps)):
        members = [i for i in range(len(ps)) if mask >> i & 1]
        if not any(pair in apart for pair in combinations(members, 2)):
            cliques.append(set(members))
    maximal = [c for c in cliques if not any(c < d for d in cliques)]
    return [[ps[i] for i in sorted(c)] for c in sorted(maximal, key=lambda c: (min(c), max(c)))]


def rank_group_lines(result: dict) -> list[str]:
    groups = rank_groups(result)
    lines = [f"- 第{k}群: {'・'.join(SHORT.get(p, p) for p in g)}" for k, g in enumerate(groups, 1)]
    if len({p for g in groups for p in g}) < sum(map(len, groups)):
        lines += ["", "複数の群に入っている党は、どちらの群の党とも区別できないことを表します。"]
    return lines


def alerts(result: dict) -> list[str]:
    """誤差を超えて動いた党の一行ずつの知らせ。"""
    lines = []
    for party, r in result["parties"].items():
        for c in r["changes"]:
            if c["beyond_error"]:
                lines.append(f"{party}: {c['months']}か月で{c['dx'] * 100:+.1f}ポイント"
                             f"(±{2 * c['dx_sd'] * 100:.1f}、{c['from']}→{result['tau']})")
    return lines


def chart(result: dict, path: Path, since: str = "2024-01-01") -> Path:
    """党ごとの小さな図。線と帯は平滑化の値と±2SD、灰色の線はその時点までのデータだけによる値。
    党によって水準が10倍以上違うので、縦軸は党ごとにとる。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter, MonthLocator

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    parties = sorted(result["parties"], key=lambda p: -result["parties"][p]["x"])
    cols = 4
    rows = math.ceil(len(parties) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.6 * rows), squeeze=False)
    for ax, party in zip(axes.flat, parties):
        s = [r for r in result["parties"][party]["series"] if r["tau"] >= since]
        t = [date.fromisoformat(r["tau"]) for r in s]
        pct = lambda k: [100 * r[k] for r in s]  # noqa: E731
        ax.fill_between(t, pct("x_lo"), pct("x_hi"), color="#257de0", alpha=0.18, linewidth=0)
        ax.plot(t, pct("x_f"), color="#9c9c9c", linewidth=1.2, label="その時点までのデータによる値")
        ax.plot(t, pct("x"), color="#257de0", linewidth=2, label="全データによる値(帯は±2SD)")
        moved = [c for c in result["parties"][party]["changes"] if c["beyond_error"]]
        title = f"{party}  {100 * result['parties'][party]['x']:.1f}%"
        ax.set_title(title + ("  ▲誤差を超えた変化" if moved else ""), fontsize=10, color="#191919", loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors="#666666")
        ax.xaxis.set_major_locator(MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(DateFormatter("%y/%m"))
        ax.set_xlim(t[0], t[-1])
    for ax in list(axes.flat)[len(parties):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, fontsize=9, frameon=False)
    fig.suptitle(f"党勢指数v4.1(衆院の議席の割合の尺度、%)  世論調査は{result['polls_last']}まで",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def window_has_national(t0: date, t1: date, national_dates: set[date]) -> bool:
    return any(t0 < d <= t1 for d in national_dates)


def _realtime_job(job):
    party, obs, base_p, tau, horizons, first_p = job
    t1 = ss._t(tau)
    if not any(lv == sp.POLL and t <= t1 for lv, t in zip(obs.level, obs.t)):
        return party, tau.isoformat(), []
    params, _ = sp.fit_poll_params(obs, base_p, until=t1)
    out = []
    for h in horizons:
        t0 = _months_before(tau, h)
        if t0 < first_p:
            continue
        dz, sd = glm.change_posterior(obs, params, ss._t(t0), t1)
        out.append({"months": h, "from": t0.isoformat(), "dz": dz, "dz_sd": sd})
    return party, tau.isoformat(), out


def judge_realtime(rows: dict[str, dict[str, list[dict]]], national_dates: set[date]) -> list[dict]:
    """rows[月末][党]の変化を、月末と期間ごとに全党でHolm法にかけ、誤差を超えたものを返す。
    election は、変化の期間の中に国政選挙があったか。"""
    from scipy.stats import norm

    hits = []
    for tau, by_party in sorted(rows.items()):
        by_h: dict[int, list[tuple[str, dict]]] = {}
        for party, changes in by_party.items():
            for c in changes:
                by_h.setdefault(c["months"], []).append((party, c))
        for h, items in sorted(by_h.items()):
            pv = [2 * norm.sf(abs(c["dz"]) / c["dz_sd"]) if c["dz_sd"] > 0 else 1.0 for _, c in items]
            for (party, c), sig in zip(items, glm.holm_significant(pv)):
                if sig:
                    hits.append({"tau": tau, "party": party, **c, "election": window_has_national(
                        date.fromisoformat(c["from"]), date.fromisoformat(tau), national_dates)})
    return hits


def realtime(start: tuple[int, int] = (2021, 11), end: tuple[int, int] | None = None,
             horizons: tuple[int, ...] = (1, 3, 6), workers: int | None = None) -> Path:
    """各月末に、その時点までのデータだけで世論調査の部分のパラメータを推定し直し、変化を判定する。
    その時点で「誤差を超えた」と言えたかを見るためのもの。選挙の部分のパラメータ(q_xなど)は、
    全期間で推定したv3の値のまま。1件ごとにチェックポイントへ書き出し、書き出し済みは飛ばす。"""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    from .trend import month_ends

    nat, full, base, polls, first = load_inputs()
    params_full = sp.load_poll_params(base, PARAMS_PATH)
    if end is None:
        last = date.fromisoformat(max(p.end for p in polls))
        end = (last.year, last.month)
    ends = month_ends(start, end)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ck = OUT_DIR / "realtime_partial.json"
    done: dict[str, dict[str, list]] = json.loads(ck.read_text()) if ck.exists() else {}
    jobs = []
    for party in params_full:
        obs = sp.with_polls(nat[party], sp.poll_events(polls, party, first[party]))
        for tau in ends:
            if tau > first[party] and party not in done.get(tau.isoformat(), {}):
                jobs.append((party, obs, base[party], tau, horizons, first[party]))
    with ProcessPoolExecutor(workers) as ex:
        for fut in as_completed([ex.submit(_realtime_job, j) for j in jobs]):
            party, tau, changes = fut.result()
            done.setdefault(tau, {})[party] = changes
            ck.write_text(json.dumps(done, ensure_ascii=False))
    national_dates = {o.events[i].vote_date for o in full.values()
                      for i, lv in enumerate(o.level) if lv in ss.NATIONAL_LEVELS}
    out = {"start": ends[0].isoformat(), "end": ends[-1].isoformat(), "horizons": list(horizons),
           "hits": judge_realtime(done, national_dates), "rows": done}
    path = OUT_DIR / f"realtime_{date.today().isoformat()}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    ck.unlink(missing_ok=True)
    return path


def refit_reason() -> str | None:
    """世論調査の部分のパラメータはv3のパラメータを固定して推定したものなので、v3が推定し直されたら
    (国政選挙のあと)こちらも推定し直す。調査方式の切り替えの表が変わったときも同じ。"""
    if not PARAMS_PATH.exists():
        return "保存済みのv4.1のパラメータがない"
    _, base_meta, _ = glm.load_params(glm.PARAMS_PATH)
    return sp.poll_refit_reason(base_meta, PARAMS_PATH)


def notify(title: str, body: str) -> None:
    import subprocess

    subprocess.run(["notify-send", "--app-name=党勢指数", "--expire-time=0", title, body], check=False)


NOTES_DIR = ROOT / "notes"
UPDATES_DIR = NOTES_DIR / "v41_updates"
STATE_PATH = OUT_DIR / "alert_state.json"
INTRO_URL_PATH = NOTES_DIR / "v41_intro_url.txt"
# 次の更新記事に一度だけ載せる節(Markdown)。載せたら記事のフォルダへ移すので、その次の記事には出ない
NEXT_NOTICE_PATH = NOTES_DIR / "v41_next_notice.md"


def moving(result: dict) -> set[tuple[str, int]]:
    """どれかの期間で誤差を超えて動いた(党, 向き)。向きは+1か-1。"""
    return {(party, 1 if c["dx"] > 0 else -1) for party, r in result["parties"].items()
            for c in r["changes"] if c["beyond_error"]}


def new_moves(result: dict, state_path: Path) -> set[tuple[str, int]]:
    """前回の確認では誤差の範囲だった(党, 向き)のうち、今回誤差を超えたもの。同じ動きが続く間は
    毎回知らせないためのもの。今回の状態をstate_pathに書き残す。"""
    prev = set()
    if state_path.exists():
        prev = {(p, s) for p, s in json.loads(state_path.read_text())["moving"]}
    now_ = moving(result)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({"tau": result["tau"], "moving": sorted(now_)}, ensure_ascii=False))
    return now_ - prev


def update_markdown(result: dict, moves: set[tuple[str, int]], intro_url: str | None, notice: str = "") -> str:
    """誤差を超えた動きを知らせる記事の下書き(定型の文面に数値と図を入れたもの)。noticeは「読み方の注意」の
    前に挟む節。"""
    parties = sorted({p for p, _ in moves}, key=lambda p: PARTY_ORDER.index(p) if p in PARTY_ORDER else 99)
    who = "・".join(SHORT.get(p, p) for p in parties)
    d = date.fromisoformat(result["tau"])
    day = f"{d.year}年{d.month}月{d.day}日"
    intro = f"[紹介記事]({intro_url})" if intro_url else "紹介記事(【紹介記事のURL】)"
    lines = [f"# {who}の党勢が誤差を超えて動きました(党勢指数v4.1、{day}まで)", "",
             f"各社の世論調査と国政選挙から推定する党勢指数v4.1で、{day}までの調査により、次の変化が誤差"
             f"(±2SD)を超えました。v4.1の作りと過去の推移は、{intro}にまとめています。", ""]
    for p in parties:
        for c in result["parties"][p]["changes"]:
            if c["beyond_error"] and (p, 1 if c["dx"] > 0 else -1) in moves:
                f0 = date.fromisoformat(c["from"])
                lines.append(f"- {SHORT.get(p, p)}: {c['months']}か月({f0.month}月{f0.day}日から)で"
                             f"{c['dx'] * 100:+.1f}ポイント(誤差は±{2 * c['dx_sd'] * 100:.1f})")
    lines += ["", "値は、推定された衆院の議席の割合です。8党を同時に見ているので、多重比較の補正をかけています。", "",
              "## 各党の現在の値", "", f"{day}までの調査による、各党の推定された衆院の議席の割合です。括弧内は±2SDの範囲です。", ""]
    for p, r in sorted(result["parties"].items(), key=lambda kv: -kv[1]["x"]):
        lines.append(f"- {SHORT.get(p, p)}: {100 * r['x']:.1f}%({100 * r['x_lo']:.1f}〜{100 * r['x_hi']:.1f}%)")
    lines += ["", "図1の右の列は、誤差を考慮して党を群に分けたものです。同じ群の党どうしの順位は誤差の範囲で、"
              "区別できません。2つの群に入っている党は、どちらの群の党とも区別できないことを表します。"
              "全ての2党の組を同時に比べるので、多重比較の補正をかけています。", "",
              "![](images/v41_rank.png)",
              "*図1 各党の現在の値(推定された衆院の議席の割合、%、対数目盛り)。線は±2SD。右の列は群で、縦線で結んだ党"
              "どうしは誤差の範囲で区別できない。誤差の線が離れていても、多重比較の補正のため区別できないことがある。*", "",
              "## 推移", "",
              "![](images/v41_all.png)", "*図2 全党の推移(推定された衆院の議席の割合、%、対数目盛り)。破線は国政選挙、下の帯は首相の在任期間。*", "",
              "![](images/v41_bands.png)", "*図3 党ごとの推移と±2SDの帯。破線は国政選挙。*", "",
              *([notice.strip(), ""] if notice.strip() else []),
              "## 読み方の注意", "",
              "- 直近の値は、後の調査が加わると少し変わります",
              "- 選挙の議席の予測ではありません。支持率の動きを議席の割合の目盛りに換算したものです", "",
              "## 著作権について", "",
              "分析のコードは[GitHub](https://github.com/hrkimura/seiryoku-shisu)にMITライセンスで公開し、"
              "自由に使ってもらって構いません。ただしこの記事の文章と図の著作権は放棄していません。政党支持率の"
              "数値は、英語版Wikipedia「Opinion polling for the next Japanese general election」などの表"
              "(CC BY-SA 4.0)から取得しました。元の調査は各報道機関によるものです。", "",
              "## AI活用について", "",
              "分析の設計・実装と、この記事の文面のひな形には、AI(Claude)を活用しています。この記事は、"
              "計算結果をひな形に入れて自動で作ったものです。", ""]
    return "\n".join(lines)


def _tex_inline(t: str) -> str:
    import re

    t = t.replace("\\", "\\textbackslash{}").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#").replace("_", "\\_")
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)",
                  lambda m: "\\href{%s}{%s}" % (m.group(2).replace("\\_", "_"), m.group(1)), t)


def md_to_tex(md: str) -> str:
    """note用の下書き(見出し・箇条書き・画像とキャプション・リンクだけ)を、確認用PDFのTeXにする。"""
    import re

    src = md.splitlines()
    out = [r"\documentclass[a4paper,11pt]{ltjsarticle}",
           r"\usepackage{geometry,enumitem,graphicx,float,caption,hyperref}", r"\geometry{margin=25mm}",
           r"\hypersetup{colorlinks=true,urlcolor=blue,linkcolor=black}",
           r"\title{%s}\author{}\date{}" % _tex_inline(src[0].removeprefix("# ")), r"\begin{document}", r"\maketitle", ""]
    in_list = False
    i = 1
    while i < len(src):
        line = src[i]
        if line.startswith("- "):
            if not in_list:
                out.append(r"\begin{itemize}[nosep]")
                in_list = True
            out.append(r"\item " + _tex_inline(line[2:]))
            i += 1
            continue
        if in_list:
            out.append(r"\end{itemize}")
            in_list = False
        if line.startswith("### "):
            out.append(r"\subsection*{%s}" % _tex_inline(line[4:]))
        elif line.startswith("## "):
            out.append(r"\section*{%s}" % _tex_inline(line[3:]))
        elif line.startswith("!["):
            img = re.search(r"\(([^)]+)\)", line).group(1)
            cap = src[i + 1].strip("*") if i + 1 < len(src) else ""
            out += [r"\begin{figure}[H]\centering", r"\includegraphics[width=\textwidth]{%s}" % img,
                    r"\caption*{%s}" % _tex_inline(cap), r"\end{figure}"]
            i += 1
        else:
            out.append(_tex_inline(line))
        i += 1
    if in_list:
        out.append(r"\end{itemize}")
    out.append(r"\end{document}")
    return "\n".join(out) + "\n"


def build_pdf(md_path: Path) -> Path | None:
    """下書きの隣に確認用のPDFを作る。lualatexが失敗したらNone。"""
    import subprocess

    tex = md_path.with_suffix(".tex")
    tex.write_text(md_to_tex(md_path.read_text(encoding="utf-8")), encoding="utf-8")
    for _ in range(2):
        r = subprocess.run(["lualatex", "-interaction=nonstopmode", tex.name], cwd=tex.parent,
                           capture_output=True, text=True)
    pdf = tex.with_suffix(".pdf")
    return pdf if r.returncode == 0 and pdf.exists() else None


def national_dates() -> list[date]:
    _, full, _, _, _ = load_inputs()
    return sorted({o.events[i].vote_date for o in full.values()
                   for i, lv in enumerate(o.level) if lv in ss.NATIONAL_LEVELS})


def chart_hits(result: dict, national_dates: list[date], realtime_dir: Path | None = None) -> dict:
    """更新記事の図の点。最新のrealtime_*.jsonの月ごとの判定に、今回の計算で誤差を超えている変化を
    result["tau"]の判定として足す。realtime_*.jsonが無ければ今回の分だけ。"""
    files = sorted((realtime_dir or OUT_DIR).glob("realtime_*.json"))
    hits = list(json.loads(files[-1].read_text(encoding="utf-8"))["hits"]) if files else []
    t1 = date.fromisoformat(result["tau"])
    hits += [{"party": party, "tau": result["tau"],
              "election": window_has_national(date.fromisoformat(c["from"]), t1, set(national_dates))}
             for party, r in result["parties"].items() for c in r["changes"] if c["beyond_error"]]
    return {"hits": hits}


def write_update(result: dict, moves: set[tuple[str, int]], out_dir: Path | None = None,
                 elections: list[date] | None = None) -> tuple[Path, Path | None]:
    """notes/v41_updates/<tau>/ に記事の下書き・note用ファイル・図・確認用PDFを作る。"""
    from .note_export import export

    d = out_dir or UPDATES_DIR / result["tau"]
    (d / "images").mkdir(parents=True, exist_ok=True)
    elections = national_dates() if elections is None else elections
    overlay_chart(result, d / "images" / "v41_all.png", elections, log=True)
    rank_chart(result, d / "images" / "v41_rank.png")
    history_chart(result, chart_hits(result, elections), elections, d / "images" / "v41_bands.png")
    url = INTRO_URL_PATH.read_text().strip() if INTRO_URL_PATH.exists() else None
    md = d / "v41_update_draft.md"
    used = d / "notice.md"
    source = next((p for p in (NEXT_NOTICE_PATH, used) if p.exists()), None)
    notice = source.read_text(encoding="utf-8") if source else ""
    md.write_text(update_markdown(result, moves, url or None, notice), encoding="utf-8")
    export(md)
    pdf = build_pdf(md)
    if source == NEXT_NOTICE_PATH:
        source.replace(used)
    return md, pdf


# 主な各社は月1回ずつ調査し、調査日は週末に集まって平均6.5日おきに来る(2026-12に数えた)。
# 7日取れなければ少なくとも1回分の週末の調査を取りこぼしているので、そこで初めて知らせる。
RATE_LIMIT_GRACE_SECONDS = 7 * 24 * 3600


def tolerate_rate_limit(err: Exception, last_success: float | None, now_ts: float) -> bool:
    """再試行しても429・503が続いたとき、前回の取得成功から猶予内なら翌日に回してよいか。"""
    import requests

    status = getattr(getattr(err, "response", None), "status_code", None)
    if not isinstance(err, requests.exceptions.HTTPError) or status not in (429, 503):
        return False
    return last_success is not None and now_ts - last_success < RATE_LIMIT_GRACE_SECONDS


def watch(workers: int | None = None) -> list[str]:
    """英語版Wikipediaの支持率の表を取り直し、新しい調査があればv4.1を計算し直す。前回は誤差の範囲
    だった党が誤差を超えて動いたら、記事の下書きを作ってデスクトップに知らせる。戻り値は知らせた行。"""
    from .fetch.wikipedia_polls import HISTORY_PATH, from_json, update_history

    def keys():
        if not HISTORY_PATH.exists():
            return set()
        return {(p.firm, p.end) for p in from_json(json.loads(HISTORY_PATH.read_text(encoding="utf-8")))}

    before = keys()
    try:
        info = update_history()
    except Exception as e:
        import time

        last = HISTORY_PATH.stat().st_mtime if HISTORY_PATH.exists() else None
        if not tolerate_rate_limit(e, last, time.time()):
            raise
        print(f"英語版Wikipediaが取得を制限しているので翌日に回す: {e}")
        return []
    new = keys() - before
    if not new:
        print("新しい調査はない", info["last"])
        return []
    print("新しい調査:", sorted(new))
    reason = refit_reason()
    if reason:
        print("v4.1のパラメータを推定し直す:", reason, flush=True)
        fit(workers)
    r = now()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"now_{r['tau']}.json"
    path.write_text(json.dumps(r, ensure_ascii=False, indent=1))
    chart(r, path.with_suffix(".png"))
    lines = alerts(r)
    print("\n".join(lines) or "誤差を超えて動いた党はない")
    moves = new_moves(r, STATE_PATH)
    if not moves:
        return []
    parties = {p for p, _ in moves}
    lines = [ln for ln in lines if ln.split(":")[0] in parties]
    md, pdf = write_update(r, moves)
    notify(f"党勢指数v4.1: 誤差を超えた変化({r['tau']})",
           "\n".join(lines) + f"\n下書き: {pdf or md}" + ("" if pdf else "(PDFは作れなかった)"))
    return lines


def detection_months(realtime_result: dict) -> dict[str, list[str]]:
    """党ごとの、期間に国政選挙を含まない変化が誤差を超えた月末(重複なし、昇順)。"""
    out: dict[str, set[str]] = {}
    for h in realtime_result["hits"]:
        if not h["election"]:
            out.setdefault(h["party"], set()).add(h["tau"])
    return {p: sorted(ms) for p, ms in out.items()}


def history_chart(result: dict, realtime_result: dict, national_dates: list[date], path: Path,
                  since: str = "2021-10-01") -> Path:
    """記事用の図。党ごとに、全データによる党勢と±2SDの帯、国政選挙の日(破線)、その時点までの
    データだけで誤差を超えた変化と判定された月(橙の点)を描く。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter, MonthLocator

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    hits = detection_months(realtime_result)
    parties = sorted(result["parties"], key=lambda p: -result["parties"][p]["x"])
    cols = 2
    rows = math.ceil(len(parties) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 2.5 * rows), squeeze=False, layout="constrained")
    for ax, party in zip(axes.flat, parties):
        s = [r for r in result["parties"][party]["series"] if r["tau"] >= since]
        t = [date.fromisoformat(r["tau"]) for r in s]
        x = {r["tau"]: 100 * r["x"] for r in s}
        for d in national_dates:
            if t[0] <= d <= t[-1]:
                ax.axvline(d, color="#9c9c9c", linewidth=0.8, linestyle=(0, (3, 3)))
        ax.fill_between(t, [100 * r["x_lo"] for r in s], [100 * r["x_hi"] for r in s],
                        color="#257de0", alpha=0.18, linewidth=0)
        ax.plot(t, [100 * r["x"] for r in s], color="#257de0", linewidth=2)
        ms = [m for m in hits.get(party, []) if m in x]
        if ms:  # 空の点をclip_on=Falseで描くと範囲が原点まで広がり、図の配置の調整が壊れる
            ax.plot([date.fromisoformat(m) for m in ms], [x[m] for m in ms], "o", color="#f47230",
                    markersize=6, markeredgecolor="white", markeredgewidth=1, clip_on=False, zorder=5)
        ax.set_title(f"{party}  {100 * result['parties'][party]['x']:.1f}%", fontsize=10, color="#191919", loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors="#666666")
        ax.xaxis.set_major_locator(MonthLocator(bymonth=(1,)))
        ax.xaxis.set_major_formatter(DateFormatter("%Y"))
        ax.set_xlim(t[0], t[-1])
    for ax in list(axes.flat)[len(parties):]:
        ax.set_visible(False)
    from matplotlib.lines import Line2D

    handles = [Line2D([], [], color="#257de0", linewidth=2, label="党勢(帯は±2SD)"),
               Line2D([], [], marker="o", linestyle="", color="#f47230", markeredgecolor="white",
                      label="その時点で誤差を超えた変化と判定した月"),
               Line2D([], [], color="#9c9c9c", linewidth=0.8, linestyle=(0, (3, 3)), label="国政選挙")]
    fig.legend(handles=handles, loc="outside upper left", ncol=3, fontsize=9, frameon=False)
    fig.get_layout_engine().set(h_pad=0.08)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


PARTY_ORDER = ("自由民主党", "日本維新の会", "国民民主党", "立憲民主党", "参政党", "公明党", "日本共産党", "いのちの党")
# dataviz の基準パレットの順番(隣り合う色の区別は検証済み)。党ごとに固定し、党を外した図でも塗り直さない
PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SHORT = {"自由民主党": "自民", "日本維新の会": "維新", "国民民主党": "国民", "立憲民主党": "立憲", "参政党": "参政",
         "公明党": "公明", "日本共産党": "共産", "いのちの党": "いのち"}


def party_colors(parties) -> dict[str, str]:
    """PARTY_ORDERの党は決まった色、それ以外の党は残りの色を名前順に割り当てる。"""
    out = {p: PALETTE[i] for i, p in enumerate(PARTY_ORDER)}
    rest = iter(PALETTE[len(PARTY_ORDER):])
    for p in sorted(set(parties) - set(out)):
        out[p] = next(rest, "#666666")
    return {p: out[p] for p in parties}


def spread_labels(ys: list[float], gap: float) -> list[float]:
    """線の端の党名が重ならないよう、下から順に間隔gap以上あける。元の並びの順で返す。"""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for k in range(1, len(order)):
        i, j = order[k], order[k - 1]
        out[i] = max(out[i], out[j] + gap)
    return out


def overlay_chart(result: dict, path: Path, national_dates: list[date], exclude: tuple[str, ...] = (),
                  since: str = "2021-10-01", log: bool = False) -> Path:
    """全党を1枚に重ねた図(帯なし)。excludeの党は描かない。線の端に党名を置く。logなら縦軸を対数にし、
    小さな党の動きも比(何倍になったか)で比べられるようにする。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter, MonthLocator, date2num
    from matplotlib.ticker import NullLocator

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    parties = [p for p in result["parties"] if p not in exclude]
    colors = party_colors(parties)
    fig, (ax, pm_ax) = plt.subplots(2, 1, figsize=(10, 5.7), sharex=True,
                                    gridspec_kw={"height_ratios": [1, 0.07], "hspace": 0.05})
    ends = []
    t_min = t_max = None
    for p in sorted(parties, key=lambda p: -result["parties"][p]["x"]):
        s = [r for r in result["parties"][p]["series"] if r["tau"] >= since]
        t = [date.fromisoformat(r["tau"]) for r in s]
        y = [100 * r["x"] for r in s]
        ax.plot(t, y, color=colors[p], linewidth=2, label=SHORT.get(p, p))
        ends.append((p, t[-1], y[-1]))
        t_min = min(t_min or t[0], t[0])
        t_max = max(t_max or t[-1], t[-1])
    for d in national_dates:
        if t_min <= d <= t_max:
            ax.axvline(d, color="#9c9c9c", linewidth=0.8, linestyle=(0, (3, 3)), zorder=0)
    if log:
        ax.set_yscale("log")
        lo, hi = ax.get_ylim()
        ticks = [v for v in (0.5, 1, 2, 5, 10, 20, 50) if lo <= v <= hi]
        ax.set_yticks(ticks, [f"{v:g}" for v in ticks])
        ax.yaxis.set_minor_locator(NullLocator())
        span = math.log10(hi) - math.log10(lo)
        ys = [10 ** y for y in spread_labels([math.log10(y) for _, _, y in ends], gap=span * 0.035)]
    else:
        ax.set_ylim(bottom=0)
        ys = spread_labels([y for _, _, y in ends], gap=ax.get_ylim()[1] * 0.035)
    for (p, t, y), yl in zip(ends, ys):
        ax.text(date2num(t) + 12, yl, f"{SHORT.get(p, p)} {y:.1f}", va="center", fontsize=9, color="#191919",
                clip_on=False)
    ax.set_xlim(t_min, t_max)
    ax.set_ylabel("推定された衆院の議席の割合(%、対数目盛り)" if log else "推定された衆院の議席の割合(%)",
                  fontsize=10, color="#666666")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=9, colors="#666666")
    ax.tick_params(axis="x", which="both", bottom=False)
    draw_pm_band(pm_ax, t_min, t_max, national_dates, fontsize=10)
    pm_ax.tick_params(labelsize=9, colors="#666666")
    pm_ax.xaxis.set_major_locator(MonthLocator(bymonth=(1,)))
    pm_ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    pm_ax.xaxis.set_minor_locator(MonthLocator(bymonth=(3, 5, 7, 9, 11)))
    pm_ax.xaxis.set_minor_formatter(DateFormatter("%-m"))
    pm_ax.tick_params(axis="x", which="minor", labelsize=7, colors="#9c9c9c")
    pm_ax.tick_params(axis="x", which="major", length=6)
    ax.legend(loc="upper left", ncol=len(parties), fontsize=9, frameon=False, bbox_to_anchor=(0, 1.08))
    fig.subplots_adjust(left=0.07, right=0.88, top=0.9, bottom=0.08)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def rank_chart(result: dict, path: Path) -> Path:
    """各党の現在の値と±2SDの誤差棒を対数の横軸に並べ、右に群(rank_groups)の所属を示す図。
    誤差棒が重なるかどうかは、2党の差が誤差を超えるかの判定(多重比較の補正込み)とは一致しないので、
    区別できるかは右の群の列で示す。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    plt.rcParams["font.family"] = "Noto Sans CJK JP"
    rs = result["parties"]
    parties = sorted(rs, key=lambda p: -rs[p]["z"])
    groups = rank_groups(result)
    colors = party_colors(parties)
    row = {p: i for i, p in enumerate(parties)}
    fig, (ax, gx) = plt.subplots(1, 2, sharey=True, figsize=(8, 0.42 * len(parties) + 1.2),
                                 gridspec_kw={"width_ratios": (7, 0.45 * len(groups) + 0.3), "wspace": 0.04})
    for p in parties:
        r, y = rs[p], row[p]
        ax.plot([100 * r["x_lo"], 100 * r["x_hi"]], [y, y], color=colors[p], linewidth=2.5, alpha=0.45,
                solid_capstyle="butt")
        ax.plot(100 * r["x"], y, "o", color=colors[p], markersize=8, markeredgecolor="white", markeredgewidth=1.5)
        ax.text(100 * r["x_hi"] * 1.06, y, f"{100 * r['x']:.1f}", va="center", fontsize=9, color="#191919")
    ax.set_xscale("log")
    lo = min(100 * rs[p]["x_lo"] for p in parties) / 1.3
    hi = max(100 * rs[p]["x_hi"] for p in parties) * 1.6
    ax.set_xlim(lo, hi)
    ticks = [v for v in (0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if lo <= v <= hi]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(range(len(parties)), [SHORT.get(p, p) for p in parties])
    ax.set_ylim(len(parties) - 0.5, -0.5)
    ax.set_xlabel("衆院の議席の割合(%、対数目盛り)。線は±2SD", fontsize=10, color="#666666")
    ax.grid(axis="x", color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10, colors="#666666")
    ax.tick_params(axis="y", length=0, labelcolor="#191919")
    for k, g in enumerate(groups):
        ys = sorted(row[p] for p in g)
        gx.plot([k, k], [ys[0], ys[-1]], color="#9c9c9c", linewidth=2, solid_capstyle="round")
        gx.plot([k] * len(ys), ys, "o", color="#191919", markersize=5)
    gx.set_xlim(-0.6, len(groups) - 0.4)
    gx.set_xticks(range(len(groups)), [str(k) for k in range(1, len(groups) + 1)])
    gx.xaxis.set_ticks_position("top")
    gx.set_title("群", fontsize=10, color="#666666", pad=18)
    gx.tick_params(axis="x", length=0, labelsize=9, colors="#666666")
    gx.tick_params(axis="y", length=0)
    for side in ("top", "right", "bottom", "left"):
        gx.spines[side].set_visible(False)
    d = date.fromisoformat(result["tau"])
    fig.suptitle(f"{d.year}年{d.month}月{d.day}日までの調査による値", x=0.01, ha="left", fontsize=11)
    fig.subplots_adjust(left=0.1, right=0.98, top=1 - 0.75 / fig.get_figheight(), bottom=0.7 / fig.get_figheight())
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("fit", "validate", "now", "watch", "realtime"))
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    if args.command == "fit":
        print(json.dumps(fit(args.workers), ensure_ascii=False, indent=1))
    elif args.command == "validate":
        print(validate(args.workers))
    elif args.command == "watch":
        watch(args.workers)
    elif args.command == "realtime":
        print(realtime(workers=args.workers))
    else:
        r = now()
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUT_DIR / f"now_{r['tau']}.json"
        path.write_text(json.dumps(r, ensure_ascii=False, indent=1))
        for party, v in r["parties"].items():
            print(f"{party} {v['x']:.3f} [{v['x_lo']:.3f}, {v['x_hi']:.3f}]")
        print("\n".join(rank_group_lines(r)))
        print("\n".join(alerts(r)) or "誤差を超えて動いた党はない")
        print(path)
        print(chart(r, path.with_suffix(".png")))


if __name__ == "__main__":
    main()
