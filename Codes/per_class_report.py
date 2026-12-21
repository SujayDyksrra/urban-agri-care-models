"""Per-class accuracy of several models on the normal test set and the phone-style test set.

    python Codes/per_class_report.py --model v3=models/runs/disease_20261214-0358 \
        --model run1=models/runs/disease_rw_20261221-1910 --model run2=models/runs/disease_rw2 \
        --data ~/UrbanAgriCare_local/Datasets_v3 --rw ~/UrbanAgriCare_local/realworld --out evaluation_results/per_class
Photos are prepared like the backend does (EXIF, 224 bilinear, -1..1). Writes per_class.csv and per_class.txt.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agri_common as ac  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", action="append", required=True, help="name=run folder")
ap.add_argument("--data", required=True)
ap.add_argument("--rw", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
import model_io  # noqa: E402

data, rw = Path(a.data).expanduser(), Path(a.rw).expanduser()
names = ac.class_names_for("disease", data)
sets = {"test": ac.list_split(data, "test", "disease"),
        "phone": ac.list_folder(rw / "phone_style" / "test", "disease", data)}


def load(p):
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB").resize(ac.IMAGE_SIZE, Image.BILINEAR)
    return np.asarray(im, np.float32) / 127.5 - 1.0


models = [(n, model_io.load_keras(Path(r) / "disease_classifier.keras")) for n, r in (s.split("=", 1) for s in a.model)]
acc = {}  # (set, model, class) -> accuracy
counts = {}
for sname, split in sets.items():
    y = np.asarray(split.labels)
    x = np.stack([load(p) for p in split.paths])
    for mname, m in models:
        pred = m.predict(x, batch_size=64, verbose=0).argmax(1)
        for i, c in enumerate(names):
            sel = y == i
            counts[(sname, c)] = int(sel.sum())
            acc[(sname, mname, c)] = float((pred[sel] == i).mean()) if sel.any() else float("nan")
        acc[(sname, mname, "ALL")] = float((pred == y).mean())
        print(f"done {sname} {mname}", flush=True)
    del x

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
mn = [n for n, _ in models]
header = ["class"] + [f"test_{n}" for n in mn] + [f"phone_{n}" for n in mn] + ["test_photos", "phone_photos"]
rows = []
for c in names + ["ALL"]:
    rows.append([c] + [f"{100 * acc[('test', n, c)]:.1f}" for n in mn] + [f"{100 * acc[('phone', n, c)]:.1f}" for n in mn]
                + [counts.get(("test", c), sum(counts[("test", k)] for k in names)),
                   counts.get(("phone", c), sum(counts[("phone", k)] for k in names))])
with open(out / "per_class.csv", "w", newline="") as f:
    csv.writer(f).writerows([header] + rows)
w = max(len(c) for c in names) + 2
lines = [f"{'class':{w}s}" + "".join(f"{h:>12s}" for h in header[1:])]
lines += [f"{r[0]:{w}s}" + "".join(f"{str(v):>12s}" for v in r[1:]) for r in rows]
better = [c for c in names if all(acc[("phone", n, c)] > acc[("phone", mn[0], c)] for n in mn[1:2])]
lines.append(f"\nClasses where {mn[1]} beats {mn[0]} on phone-style: {len(better)} of {len(names)}")
if len(mn) > 2:
    b2 = [c for c in names if acc[("phone", mn[2], c)] > acc[("phone", mn[0], c)]]
    lines.append(f"Classes where {mn[2]} beats {mn[0]} on phone-style: {len(b2)} of {len(names)}")
text = "\n".join(lines)
print(text)
(out / "per_class.txt").write_text(text + "\n")
print("READY")
