"""Old vs new disease model on lab-style AND real-world-style photos, with and without leaf crop.

    python Codes/compare_realworld.py --old models/runs/disease_20261214-0358 --new models/runs/disease_rw_X \
        --data ~/UrbanAgriCare_local/Datasets_v3 --rw ~/UrbanAgriCare_local/realworld --out evaluation_results/realworld

Test sets:
  clean        the usual test split (same kind of photos as training)
  phone_style  test photos put on unseen busy backgrounds with phone-camera problems
  plantdoc     real web/field photos from PlantDoc (only if <rw>/plantdoc/test exists)
Photos are prepared like the backend does (EXIF rotation, 224 bilinear, -1..1).

Decision (printed last): ADOPT the new model only if its clean accuracy is at
most 1 point below the old one AND it is better on phone_style (and on
plantdoc, when present). Leaf crop is recommended only if it helps the chosen
model on the real-world sets without costing more than 0.3 pt on clean.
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

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--old", required=True)
ap.add_argument("--new", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--rw", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--clean-per-class", type=int, default=0, help="0 = whole test split")
a = ap.parse_args()

import tensorflow as tf  # noqa: E402
import model_io  # noqa: E402

data, rw = Path(a.data).expanduser(), Path(a.rw).expanduser()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
names = json.loads((Path(a.old) / "disease_class_names.json").read_text())
assert names == json.loads((Path(a.new) / "disease_class_names.json").read_text())

sets = {
    "clean": ac.limit_split(ac.list_split(data, "test", "disease"), a.clean_per_class, 5),
    "phone_style": ac.list_folder(rw / "phone_style" / "test", "disease", data),
}
if (rw / "plantdoc" / "test").is_dir():
    sets["plantdoc"] = ac.list_folder(rw / "plantdoc" / "test", "disease", data)


def load(path, crop):
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if crop:
            im = leaf_crop.crop_to_leaf(im)
        return np.asarray(im.resize(ac.IMAGE_SIZE, Image.BILINEAR), np.float32) / 127.5 - 1.0


models = {"old": model_io.load_keras(Path(a.old) / "disease_classifier.keras"),
          "new": model_io.load_keras(Path(a.new) / "disease_classifier.keras")}
results = {}
lines = []
for set_name, split in sets.items():
    y = np.asarray(split.labels)
    crops = [ac.crop_of_class(c) for c in split.disease]
    for crop in (False, True):
        x = np.stack([load(p, crop) for p in split.paths])
        for m_name, model in models.items():
            pred = model.predict(x, batch_size=64, verbose=0).argmax(1)
            acc = float((pred == y).mean())
            right_crop = float(np.mean([ac.crop_of_class(names[p]) == c for p, c in zip(pred, crops)]))
            key = f"{set_name}|{'crop' if crop else 'full'}|{m_name}"
            results[key] = {"accuracy": acc, "right_crop": right_crop, "photos": len(y)}
            line = f"{set_name:12s} {'leaf-crop' if crop else 'full photo':10s} {m_name:4s} accuracy {acc:7.2%}  right crop {right_crop:7.2%}  ({len(y)} photos)"
            print(line, flush=True)
            lines.append(line)
        del x

r = lambda s, mode, m: results[f"{s}|{mode}|{m}"]["accuracy"]  # noqa: E731
real_sets = [s for s in sets if s != "clean"]
clean_ok = r("clean", "full", "new") >= r("clean", "full", "old") - 0.01
real_better = all(r(s, "full", "new") > r(s, "full", "old") for s in real_sets)
choice = "new" if clean_ok and real_better else "old"
crop_helps = (all(r(s, "crop", choice) >= r(s, "full", choice) for s in real_sets)
              and any(r(s, "crop", choice) > r(s, "full", choice) for s in real_sets)
              and r("clean", "crop", choice) >= r("clean", "full", choice) - 0.003)

summary = [
    "",
    f"clean accuracy within 1 pt of old: {clean_ok}  ({r('clean','full','old'):.2%} -> {r('clean','full','new'):.2%})",
    *[f"better on {s}: {r(s,'full','new') > r(s,'full','old')}  ({r(s,'full','old'):.2%} -> {r(s,'full','new'):.2%})" for s in real_sets],
    f"leaf crop helps the {choice} model: {crop_helps}",
    f"LEAF_CROP={'on' if crop_helps else 'off'}",
    "ADOPT" if choice == "new" else "KEEP_OLD",
]
print("\n".join(summary))
(out / "report.txt").write_text("\n".join(lines + summary) + "\n")
ac.write_json(out / "results.json", {"results": results, "adopt": choice == "new", "leaf_crop": crop_helps,
                                      "old": a.old, "new": a.new})

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {"clean": "Test set\n(lab-style)", "phone_style": "Phone-style\n(busy background, light, blur)",
              "plantdoc": "PlantDoc\n(real field photos)"}
    xs = np.arange(len(sets))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (m, mode, colour, lab) in enumerate([("old", "full", "#9aa5b1", "Current model (v3)"),
                                                ("new", "full", "#2a9d8f", "New model"),
                                                ("new", "crop", "#1d6b62", "New model + leaf crop")]):
        vals = [r(s, mode, m) * 100 for s in sets]
        bars = ax.bar(xs + (i - 1) * 0.27, vals, 0.25, label=lab, color=colour)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(xs, [labels[s] for s in sets])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Accuracy on lab-style vs real-world-style photos")
    fig.tight_layout()
    fig.savefig(out / "realworld_accuracy.png", dpi=150)
except Exception as e:
    print(f"(chart skipped: {e})")
