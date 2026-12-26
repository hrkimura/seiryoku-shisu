"""result.json と facts.csv から表を作り、REPORT.md の <!-- 表:名前 --> と <!-- /表 --> の間を書き換える。"""
import json
import re

from prepare import HERE, read, source


def table(head: list[str], rows: list[list]) -> str:
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [head, ["---"] * len(head), *rows])


def share(v: list[bool]) -> str:
    return f"{100 * sum(v) / len(v):.0f}%({sum(v)}/{len(v)})" if v else "—"


def interval(x) -> str:
    return f"{100 * x[0]:.0f}〜{100 * x[1]:.0f}%"


def build(r: dict, facts: list[dict], src: dict[str, dict]) -> dict[str, str]:
    d, ci = r["party"], r["ci"]
    miss = [f for f in facts if f["verdict"] == "合わない"]
    if len(miss) != sum(len(v["fit"]) - sum(v["fit"]) for v in d.values()):
        raise ValueError("合わない主張の数が result.json と違う")
    return {
        "事実": table(["党", "調べた主張", "判定できた", "合う", "90%区間", "相対誤差の中央値", "判定できない(出典に届かず/統計なし/何を指すか不明)"],
                    [[p, v["claims"], len(v["fit"]), share(v["fit"]), interval(ci["fit"][p]) if v["fit"] else "—",
                      f"{100 * sorted_median(v['err']):.1f}%" if v["err"] else "—",
                      "/".join(str(v["reasons"].get(k, 0)) for k in ("出典に届かず", "統計なし", "何を指すか不明"))] for p, v in d.items()]),
        "目標": table(["党", "目標", "財源か工程あり", "90%区間", "前後400字だけ", "財源あり", "工程あり"],
                    [[p, len(v["support"]), share(v["support"]), interval(ci["support"][p]) if v["support"] else "—",
                      share(v["support_near"]), share(v["funded"]), share(v["timed"])] for p, v in d.items()]),
        "文書": table(["党", "文字数", "数字を含む文", "1万字あたり", "事実", "目標", "効果・費用", "対象外", "読み取れない"],
                    [[p, f"{v['chars']:,}", v["n"], f"{1e4 * v['n'] / v['chars']:.0f}", *(v["labels"][c] for c in "FGEX"),
                      f"{v['labels']['U']}({100 * v['labels']['U'] / v['n']:.0f}%)"] for p, v in d.items()]),
        "合わない": table(["党(選挙)", "主張", "統計の値", "相対誤差", "時点", "注記"],
                      [[f"{src[f['key']]['party']}({src[f['key']]['election']})", f["claim"], f"[{f['stat']}]({f['url']})",
                        f"{100 * float(f['err']):.1f}%", f["asof"], f["note"]]
                       for f in sorted(miss, key=lambda f: -float(f["err"]))]),
        "順位": table(["党", *(f"{n}: 中央値(90%区間)" for n in ("主な結果", "前後400字だけ", "超・以上を片側だけ"))],
                    [[p, *(f"{r[k]['boot'][i][1]:.0f}({r[k]['boot'][i][0]:.0f}〜{r[k]['boot'][i][2]:.0f})"
                           for k in ("main", "near_only", "one_sided"))] for i, p in enumerate(r["main"]["party"])]),
    }


def sorted_median(v: list[float]) -> float:
    s, n = sorted(v), len(v)
    return (s[(n - 1) // 2] + s[n // 2]) / 2


def fill(text: str, tables: dict[str, str]) -> str:
    names = re.findall(r"<!-- 表:(.+?) -->", text)
    if sorted(names) != sorted(tables):
        raise ValueError(f"REPORT.md の表 {names} が、作る表 {list(tables)} と違う")
    return re.sub(r"(<!-- 表:(.+?) -->\n).*?(<!-- /表 -->)", lambda m: m[1] + tables[m[2]] + "\n" + m[3], text, flags=re.S)


if __name__ == "__main__":
    p = HERE / "REPORT.md"
    tables = build(json.loads((HERE / "result.json").read_text("utf-8")), read(HERE / "facts.csv"), source())
    p.write_text(fill(p.read_text("utf-8"), tables), "utf-8")
