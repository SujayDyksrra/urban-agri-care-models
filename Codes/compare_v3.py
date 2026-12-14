"""Compare the v2 disease model with the v3 one (trained with the extra rice photos).

Both models are scored on the v3 VALIDATION split (that is what decides), and
on the v3 test split (for the report only). v3 is adopted only if:
  * its validation macro F1 is higher,
  * its rice recall (validation, all rice photos) is higher, and
  * no other crop's validation accuracy drops by more than 0.5 points.
Writes <out>/decision.txt and prints ADOPT or KEEP on the last line.
"""
import argparse, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agri_common as ac  # noqa: E402
from evaluate import evaluate  # noqa: E402


def per_class(report):
    rows, on = {}, False
    for line in report.splitlines():
        if line.startswith("class"):
            on = True
            continue
        if on:
            if line.startswith("(sorted"):
                break
            parts = line.rsplit(None, 4)
            if len(parts) == 5:
                name, p, r, f, s = parts
                rows[name.strip()] = (float(r), int(s))
    return rows


def by_crop(rows):
    hit, tot = defaultdict(float), defaultdict(int)
    for c, (r, s) in rows.items():
        k = ac.crop_of_class(c)
        hit[k] += r * s
        tot[k] += s
    return {k: hit[k] / tot[k] for k in tot if tot[k]}


ap = argparse.ArgumentParser()
ap.add_argument("--old", required=True, help="v2 disease_classifier.tflite")
ap.add_argument("--new", required=True, help="v3 disease_classifier.tflite")
ap.add_argument("--data", required=True, help="Datasets_v3")
ap.add_argument("--out", required=True)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)

res = {}
for tag, m in (("v2", a.old), ("v3", a.new)):
    for split in ("valid", "test"):
        r = evaluate(m, "disease", Path(a.data), split=split, out_dir=out / f"{tag}_{split}", quiet=True)
        res[tag, split] = (r, per_class(r["report"]))

lines = ["v2 vs v3 disease model (both scored on Datasets_v3)", ""]
for split in ("valid", "test"):
    lines.append(f"{split}:")
    for tag in ("v2", "v3"):
        r, rows = res[tag, split]
        crops = by_crop(rows)
        lines.append(f"  {tag}: accuracy {r['accuracy']:.2%}  macro F1 {r['macro_f1']:.4f}  "
                     + "  ".join(f"{k} {v:.2%}" for k, v in sorted(crops.items())))
    lines.append("")

v2r, v2rows = res["v2", "valid"]
v3r, v3rows = res["v3", "valid"]
c2, c3 = by_crop(v2rows), by_crop(v3rows)
rice = next((k for k in c3 if "rice" in k.lower()), None)
ok_f1 = v3r["macro_f1"] > v2r["macro_f1"]
ok_rice = rice is not None and c3[rice] > c2.get(rice, 0)
drops = {k: c2[k] - c3.get(k, 0) for k in c2 if k != rice}
ok_other = all(d <= 0.005 for d in drops.values())
lines += ["Decision (validation):",
          f"  macro F1 higher:        {ok_f1}  ({v2r['macro_f1']:.4f} -> {v3r['macro_f1']:.4f})",
          f"  rice accuracy higher:   {ok_rice}  ({c2.get(rice, 0):.2%} -> {c3.get(rice, 0):.2%})",
          f"  no other crop down >0.5 pt: {ok_other}  "
          + ", ".join(f"{k} {-d * 100:+.2f} pt" for k, d in sorted(drops.items())),
          "", "Rice classes (validation recall v2 -> v3):"]
for c in sorted(v3rows):
    if ac.crop_of_class(c) == rice:
        lines.append(f"  {c:30s} {v2rows.get(c, (0, 0))[0]:.3f} -> {v3rows[c][0]:.3f}")
verdict = "ADOPT" if ok_f1 and ok_rice and ok_other else "KEEP"
lines += ["", verdict]
text = "\n".join(lines)
(out / "decision.txt").write_text(text + "\n", encoding="utf-8")
print(text)
