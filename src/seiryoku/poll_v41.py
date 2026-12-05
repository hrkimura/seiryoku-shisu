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
                     "base_estimated_at": base_meta.get("estimated_at")}, "parties": fitted}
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
        out["parties"][party] = {"x": nc.x, "x_lo": nc.x_lo, "x_hi": nc.x_hi, "changes": changes, "series": series}
    glm.judge_changes(changes_by_party)
    return out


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
    (国政選挙のあと)こちらも推定し直す。"""
    if not PARAMS_PATH.exists():
        return "保存済みのv4.1のパラメータがない"
    _, base_meta, _ = glm.load_params(glm.PARAMS_PATH)
    return sp.poll_refit_reason(base_meta, PARAMS_PATH)


def notify(title: str, body: str) -> None:
    import subprocess

    subprocess.run(["notify-send", "--app-name=党勢指数", "--expire-time=0", title, body], check=False)


def watch(workers: int | None = None) -> list[str]:
    """英語版Wikipediaの支持率の表を取り直し、新しい調査があればv4.1を計算し直す。誤差を超えて
    動いた党があればデスクトップに知らせる。戻り値は知らせた行。"""
    from .fetch.wikipedia_polls import HISTORY_PATH, from_json, update_history

    def keys():
        if not HISTORY_PATH.exists():
            return set()
        return {(p.firm, p.end) for p in from_json(json.loads(HISTORY_PATH.read_text(encoding="utf-8")))}

    before = keys()
    info = update_history()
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
    if lines:
        notify(f"党勢指数v4.1: 誤差を超えた変化({r['tau']})", "\n".join(lines) + f"\n{path.with_suffix('.png')}")
    return lines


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
        print("\n".join(alerts(r)) or "誤差を超えて動いた党はない")
        print(path)
        print(chart(r, path.with_suffix(".png")))


if __name__ == "__main__":
    main()
