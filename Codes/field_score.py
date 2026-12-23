"""Run the app's disease model the way the app now does (3 views: as is, mirrored, centre 76%) on a photo set and
save every photo's probabilities and 1280-d features, so model-alone, plant-given and plant-given + field-head
numbers can all be computed offline (field_eval.py).

    AGRI_MODELS_DIR=<copy>/models backend/.venv/bin/python Codes/field_score.py --backend <read-only backend copy> \
        --name field_test --manifest ~/UrbanAgriCare_local/realworld/field_test/manifest.csv --out <dir> [--tflite other.tflite]

--root works like v4_check.py (folders with one sub-folder per class). Nothing in the backend copy is changed.
"""
from __future__ import annotations

import argparse
import csv
import glob
import importlib
import os
import sys
import time
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--manifest", default=None)
ap.add_argument("--root", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--tflite", default=None, help="score this disease model file instead of the backend's")
args = ap.parse_args()

sys.path.insert(0, args.backend)
if args.tflite:
    os.environ["AGRI_DISEASE_MODEL_FILE"] = args.tflite
C = importlib.import_module("classifier")
if args.tflite:
    C.DISEASE_MODEL_FILE = Path(args.tflite)
from PIL import Image, ImageOps  # noqa: E402

names = C._load_models()["disease_names"]
idx = {n: i for i, n in enumerate(names)}
items = []
if args.manifest:
    for r in csv.DictReader(open(Path(args.manifest).expanduser(), encoding="utf-8")):
        if r["class"] in idx:
            items.append((str(Path(r["path"]).expanduser()), r["class"], r.get("source", "")))
for root in sorted(glob.glob(str(Path(args.root).expanduser()))) if args.root else []:
    for d in sorted(Path(root).iterdir()):
        if d.is_dir() and d.name in idx:
            items += [(str(p), d.name, "") for p in sorted(d.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")]

P, F, keep = [], [], []
t0 = time.time()
for k, (path, cls, src) in enumerate(items):
    try:
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        p, f = C.run_views(im)
    except Exception as e:  # unreadable photo: skip, but say so
        print("skip", path, e)
        continue
    P.append(p.astype(np.float32))
    F.append(f.astype(np.float16))
    keep.append((path, cls, src))
    if (k + 1) % 500 == 0:
        print(f"{args.name}: {k + 1}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / f"{args.name}.npz", probs=np.stack(P), feats=np.stack(F), names=np.array(names),
                    paths=np.array([k[0] for k in keep]), classes=np.array([k[1] for k in keep]),
                    sources=np.array([k[2] for k in keep]), model=str(C.DISEASE_MODEL_FILE))
print(f"{args.name}: {len(keep)} photos saved to {out / (args.name + '.npz')} in {time.time() - t0:.0f}s")
