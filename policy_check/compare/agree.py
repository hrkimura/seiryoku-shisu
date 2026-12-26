"""200件を2回分類した結果の一致率を agreement.json に書く。"""
import json
from collections import Counter

from core import agreement
from prepare import HERE, load_labels

SEEN = {f"c{n}" if n > 999 else f"c0{n}" for n in (865, 1036, 1106, 1142, 1247, 1464, 1766, 1807, 1812)}
a, b = load_labels(HERE / "labels_first.txt"), load_labels(HERE / "labels_second.txt")
keys = (HERE / "double.txt").read_text().split()
r = {name: agreement({k: a[k] for k in ks}, {k: b[k] for k in ks})
     for name, ks in (("all", keys), ("independent", [k for k in keys if k not in SEEN]))}
(HERE / "agreement.json").write_text(json.dumps(r, ensure_ascii=False, indent=1))
print(json.dumps(r, indent=1))
print(Counter(a.values()))
print([(k, a[k], b[k]) for k in keys if a[k] != b[k]])
