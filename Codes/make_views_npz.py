"""Write <model>_field_views.npz (the format the app task uses) from a field_score.py output.

    python Codes/make_views_npz.py --scores features/field_test.npz --tflite <disease model> --out features/v4_field_views.npz

Arrays: probs [N,3,26] float32, features [N,3,1280] float16, labels (treatment labels), model_labels, class_order,
crop, source, file (relative to ~/UrbanAgriCare_local/realworld), model_sha256, in_run3_train (True if the photo or a
near copy within 10 pHash bits is in run 3's training/validation pool).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_eval import crop_of, treat_label  # noqa: E402
from leak_check import near_matches  # noqa: E402

RW = Path("~/UrbanAgriCare_local/realworld").expanduser()
ap = argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--tflite", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
d = np.load(a.scores)
from leak_check import hashes  # noqa: E402
pool = [r["path"] for f in ("field_train_v2.csv", "field_valid_v2.csv") for r in csv.DictReader(open(RW / f))]
ph = np.array([h for h in (hashes(p)[1] for p in pool) if h is not None], dtype=np.uint64)
print(len(ph), "pool photos hashed")
in_pool = []
for p in d["paths"]:
    h = hashes(str(p))[1]
    _, dist = near_matches(np.array([h], dtype=np.uint64), ph, 10)
    in_pool.append(bool(dist[0] <= 10))
arrs = dict(probs=d["probs"].astype(np.float32), features=d["feats"].astype(np.float16),
            labels=np.array([treat_label(str(c)) for c in d["classes"]]), model_labels=d["classes"], class_order=d["names"],
            crop=np.array([crop_of(str(c)) for c in d["classes"]]), source=d["sources"],
            file=np.array([str(p).replace(str(RW) + "/", "") for p in d["paths"]]),
            model_sha256=np.array(hashlib.sha256(Path(a.tflite).read_bytes()).hexdigest()), in_run3_train=np.array(in_pool))
with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:  # "file" is a reserved name for np.savez
    for k, v in arrs.items():
        with z.open(k + ".npy", "w", force_zip64=True) as f:
            np.lib.format.write_array(f, np.asanyarray(v), allow_pickle=False)
print(a.out, len(in_pool), "photos;", sum(in_pool), "in run 3's pool (or near copies)")
