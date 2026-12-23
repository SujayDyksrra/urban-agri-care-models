"""Per-class v4 vs run 3 table on the separate test sets (never used for picking).

    python Codes/run3_compare.py --tags v4 run3strict run3

Reads evaluation_results/v4_accuracy_check/features/<set>_<tag>_eval.json and writes
run3_vs_v4_per_class.csv and .md next to the pages. Clean and phone-style: model alone, one view
(what the test-set numbers have always meant). Real photos: plant given, 3 views, on the full 4,364-photo
set and on balanced_50_v2. A photo-count change is reported for every class against the first tag.
"""
import argparse
import csv
import json
from pathlib import Path

E = Path("evaluation_results/v4_accuracy_check")
F = E / "features"
ap = argparse.ArgumentParser()
ap.add_argument("--tags", nargs="+", default=["v4", "run3strict", "run3"])
a = ap.parse_args()
SETS = [("clean_test", "alone", "Clean test"), ("phone_style_test", "alone", "Phone-style test"),
        ("field_test", "plant", "Real photos (all, plant given)"), ("balanced50v2", "plant", "Real photos (balanced 50, plant given)")]
ev = {(s, t): json.loads((F / f"{s}_{t}_eval.json").read_text()) for s, _, _ in SETS for t in a.tags if (F / f"{s}_{t}_eval.json").exists()}
classes = sorted({c for d in ev.values() for c in d["per_class"]})
rows, md = [], []
for s, m, title in SETS:
    tags = [t for t in a.tags if (s, t) in ev]
    if not tags:
        continue
    md.append(f"\n### {title}\n\n| Class | n | " + " | ".join(tags) + " | change vs " + tags[0] + " (photos) |\n|---|---|" + "---|" * (len(tags) + 1))
    for c in classes:
        if c not in ev[(s, tags[0])]["per_class"]:
            continue
        n = ev[(s, tags[0])]["per_class"][c]["n"]
        vals = [ev[(s, t)]["per_class"][c][m] for t in tags]
        ch = [round((v - vals[0]) * n) for v in vals[1:]]
        rows.append({"set": s, "method": m, "class": c, "n": n, **{t: round(100 * v, 2) for t, v in zip(tags, vals)},
                     **{f"photos_{t}": x for t, x in zip(tags[1:], ch)}})
        md.append(f"| {c} | {n} | " + " | ".join(f"{100 * v:.1f}" for v in vals) + " | " + " / ".join(f"{x:+d}" for x in ch) + " |")
    md.append("| **overall top-1** | | " + " | ".join(f"**{100 * ev[(s, t)]['methods'][m]['top1']:.2f}**" for t in tags) + " | |")
    md.append("| **macro (balanced)** | | " + " | ".join(f"**{100 * ev[(s, t)]['methods'][m]['macro_top1']:.2f}**" for t in tags) + " | |")
    md.append("| **top-3** | | " + " | ".join(f"**{100 * ev[(s, t)]['methods'][m]['top3']:.2f}**" for t in tags) + " | |")
keys = list(dict.fromkeys(k for r in rows for k in r))
with open(E / "run3_vs_v4_per_class.csv", "w", newline="") as f:
    w = csv.DictWriter(f, keys)
    w.writeheader()
    w.writerows(rows)
(E / "run3_vs_v4_per_class.md").write_text("# v4 vs run 3 on the separate test sets\n" + "\n".join(md) + "\n")
print("\n".join(md))
