"""1区間分の分類を labels.txt に足す。標準入力は「ラベル: 番号 番号 …」。書かなかった番号は、読んだうえで X としたもの。"""
import sys

from prepare import HERE, load_labels, valid_label

a, b = int(sys.argv[1]), int(sys.argv[2])
got = {}
for line in sys.stdin:
    if not line.strip():
        continue
    label, nums = line.split(":")
    label = label.strip()
    assert valid_label(label), label
    for n in map(int, nums.split()):
        assert a <= n <= b and n not in got, n
        got[n] = label
p = HERE / "labels.txt"
done = load_labels(p) if p.exists() else {}
done |= {f"c{n:04d}": got.get(n, "X") for n in range(a, b + 1)}
p.write_text("".join(f"{k} {done[k]}\n" for k in sorted(done)), "utf-8")
print(len(done))
