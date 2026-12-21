"""Test photo clean-up steps BEFORE the model sees the photo, per crop. Nothing is switched on.

    python Codes/test_preprocess.py --model v3=models/runs/disease_20261214-0358/disease_classifier.keras \
        --model run1=models/runs/disease_20261214-0358/disease_classifier.keras@models/runs/disease_rw_X/best.weights.h5 \
        --data ~/UrbanAgriCare_local/Datasets_v3 --rw ~/UrbanAgriCare_local/realworld --out evaluation_results/preprocess_test

Options tested (each on its own):
  none        the photo as the app uses it today
  leaf_crop   crop to the main leaf (leaf_crop.py)
  bg_remove   cut the leaf out and put it on a plain grey background (only when a clear leaf is found)
  light_fix   white balance from the non-leaf pixels + brightness normalisation
  tta         average of 4 views (original, flipped left-right, flipped up-down, rotated 90 degrees)
Accuracy per test set (clean / phone_style / plantdoc) and per crop.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agri_common as ac  # noqa: E402
import leaf_crop  # noqa: E402
import realworld as rw  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", action="append", required=True, help="name=path.keras[@weights.h5]")
ap.add_argument("--data", required=True)
ap.add_argument("--rw", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--per-class", type=int, default=40, help="photos per class for clean and phone_style (0 = all)")
a = ap.parse_args()

import model_io  # noqa: E402

GREY = np.array([150, 148, 145], np.uint8)
CROPS = ["Tomato", "Potato", "Pepper", "Chilli", "Rice"]


def bg_remove(im: Image.Image) -> Image.Image:
    small = im.resize((rw.MASK_SIZE, rw.MASK_SIZE), Image.BILINEAR)
    m = leaf_crop._clean(leaf_crop.leaf_mask(np.asarray(small)))
    m = rw._fill_holes(rw._largest_component(m))
    if not 0.05 < m.mean() < 0.95:
        return im
    mask = Image.fromarray((m * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR)
    bg = Image.new("RGB", im.size, tuple(int(v) for v in GREY))
    return Image.composite(im, bg, mask)


def light_fix(im: Image.Image) -> Image.Image:
    x = np.asarray(im, np.float32)
    small = np.asarray(im.resize((96, 96), Image.BILINEAR))
    leaf = np.asarray(Image.fromarray(leaf_crop.leaf_mask(small).astype(np.uint8) * 255).resize(im.size)) > 127
    # White balance from non-leaf pixels (grey-world on the background), only if there is enough background.
    if (~leaf).mean() > 0.2:
        mean = x[~leaf].mean(0) + 1e-3
        gain = np.clip(mean.mean() / mean, 0.8, 1.25)
        x = x * gain
    # Brightness: bring the median brightness to ~0.45 with a gentle gamma.
    med = np.median(x.mean(-1)) / 255.0
    if 0.05 < med < 0.95:
        g = np.clip(np.log(0.45) / np.log(med), 0.7, 1.4)
        x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** g
    return Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))


STEPS = {"none": lambda im: im, "leaf_crop": leaf_crop.crop_to_leaf, "bg_remove": bg_remove, "light_fix": light_fix}


def prep(path, step):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im = STEPS[step](im)
        return np.asarray(im.resize(ac.IMAGE_SIZE, Image.BILINEAR), np.float32) / 127.5 - 1.0


data, rwd = Path(a.data).expanduser(), Path(a.rw).expanduser()
sets = {
    "clean": ac.limit_split(ac.list_split(data, "test", "disease"), a.per_class, 11),
    "phone_style": ac.limit_split(ac.list_folder(rwd / "phone_style" / "test", "disease", data), a.per_class, 11),
}
if (rwd / "plantdoc" / "test").is_dir():
    sets["plantdoc"] = ac.list_folder(rwd / "plantdoc" / "test", "disease", data)

models = {}
for spec in a.model:
    name, path = spec.split("=", 1)
    keras_path, _, weights = path.partition("@")
    m = model_io.load_keras(keras_path)
    if weights:
        m.load_weights(weights)
    models[name] = m

rows = {}  # (model, set, option) -> {crop: (right, total)}
for set_name, split in sets.items():
    y = np.asarray(split.labels)
    crops = np.asarray([ac.crop_of_class(c) for c in split.disease])
    for step in ["none", "leaf_crop", "bg_remove", "light_fix"]:
        x = np.stack([prep(p, step) for p in split.paths])
        for mname, model in models.items():
            prob = model.predict(x, batch_size=64, verbose=0)
            outs = {step: prob}
            if step == "none":  # TTA on the plain photo
                views = [x[:, :, ::-1], x[:, ::-1], np.rot90(x, 1, axes=(1, 2))]
                outs["tta"] = (prob + sum(model.predict(np.ascontiguousarray(v), batch_size=64, verbose=0)
                                          for v in views)) / 4
            for opt, pr in outs.items():
                ok = pr.argmax(1) == y
                rows[(mname, set_name, opt)] = {c: (int(ok[crops == c].sum()), int((crops == c).sum())) for c in CROPS}
                rows[(mname, set_name, opt)]["ALL"] = (int(ok.sum()), len(ok))
        print(f"done {set_name} / {step}", flush=True)

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
lines = []
for mname in models:
    for set_name in sets:
        lines.append(f"\n{mname} on {set_name}   (accuracy %, photos in brackets)")
        lines.append(f"{'option':10s} " + " ".join(f"{c:>14s}" for c in CROPS + ['ALL']))
        for opt in ["none", "leaf_crop", "bg_remove", "light_fix", "tta"]:
            r = rows[(mname, set_name, opt)]
            cells = []
            for c in CROPS + ["ALL"]:
                k, n = r[c]
                cells.append(f"{100 * k / n:6.1f} ({n:4d})" if n else f"{'-':>14s}")
            lines.append(f"{opt:10s} " + " ".join(cells))
# Verdict per model, option and crop: helps if it raises the real-world sets and costs <= 0.5 pt on clean.
lines.append("\nVerdict (helps = better on the real-world sets on average, and at most 0.5 pt lower on clean):")
for mname in models:
    for opt in ["leaf_crop", "bg_remove", "light_fix", "tta"]:
        verdict = []
        for c in CROPS:
            def acc(s, o):
                k, n = rows[(mname, s, o)][c]
                return k / n if n else None
            d_clean = (acc("clean", opt) or 0) - (acc("clean", "none") or 0)
            reals = [(acc(s, opt) - acc(s, "none")) for s in sets if s != "clean" and acc(s, "none") is not None]
            d_real = float(np.mean(reals)) if reals else 0.0
            verdict.append(f"{c}: {'HELPS' if d_real > 0.005 and d_clean >= -0.005 else 'no'} "
                           f"(real {100 * d_real:+.1f}, clean {100 * d_clean:+.1f})")
        lines.append(f"{mname:6s} {opt:10s} " + "; ".join(verdict))
text = "\n".join(lines)
print(text)
(out / "report.txt").write_text(text + "\n")
ac.write_json(out / "results.json", {"|".join(k): v for k, v in rows.items()})
print("READY")
