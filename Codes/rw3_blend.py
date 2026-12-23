"""Blend the starting model (v4 = run 2) with run 3's epoch weights and pick the blend that passes the per-class guards.

    .venv/bin/python Codes/rw3_blend.py --run models/runs/disease_rw3_<stamp> [--alphas 0.3 0.5 0.7 1.0] [--epochs 4 8 12]

weights = (1 - a) * v4 + a * run3_epoch   (weight-space ensembling, "WiSE-FT"; same architecture, so the result is
one ordinary MobileNetV2 with the same size and speed).

Every candidate is scored on VALIDATION photos only (never the test sets):
  clean valid (Datasets_v3 valid), phone-style valid, run 3's field valid (plant given: only that crop's classes).
Guards: see guards() (clean per class within 1 pt and >= 97.6% overall; phone at most 1 pt lower overall and no class
collapsing; real-photo recall per class not lower than v4).
Pick: the candidate passing all guards with the best field balanced recall; if none passes all, the one failing the
fewest class guards (ties: best field balanced recall). Writes blend_results.json and blended.weights.h5 into the run.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agri_common as ac  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--base-run", default="models/runs/disease_rw2")
ap.add_argument("--data", default="~/UrbanAgriCare_local/Datasets_v3")
ap.add_argument("--rw", default="~/UrbanAgriCare_local/realworld")
ap.add_argument("--field-valid", default="~/UrbanAgriCare_local/realworld/field_valid_v2.csv")
ap.add_argument("--alphas", type=float, nargs="*", default=[0.3, 0.5, 0.7, 1.0])
ap.add_argument("--epochs", type=int, nargs="*", default=None)
a = ap.parse_args()

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import model_io  # noqa: E402

run, base_run = Path(a.run), Path(a.base_run)
data_dir, rw_dir = Path(a.data).expanduser(), Path(a.rw).expanduser()
names = json.loads((base_run / "disease_class_names.json").read_text())
n = len(names)
CROP = [("Rice" if not any(c.startswith(x) for x in ("Chilli", "Pepper", "Potato", "Tomato")) else c.split("_")[0]) for c in names]
HEALTHY = [i for i, c in enumerate(names) if "healthy" in c.lower()]
idx = {c: i for i, c in enumerate(names)}

vc = ac.list_split(data_dir, "valid", "disease")
vp = ac.list_folder(rw_dir / "phone_style" / "valid", "disease", data_dir)
rows = [r for r in csv.DictReader(open(Path(a.field_valid).expanduser())) if r["class"] in idx]
vf = ac.Split([r["path"] for r in rows], [idx[r["class"]] for r in rows])


def ds(split):
    d = tf.data.Dataset.from_tensor_slices(split.paths).map(lambda p: ac.scale_pixels(ac.tf_load_image(p)), num_parallel_calls=tf.data.AUTOTUNE)
    return d.batch(64).prefetch(tf.data.AUTOTUNE)


sets = {"clean": (ds(vc), np.asarray(vc.labels)), "phone": (ds(vp), np.asarray(vp.labels)), "field": (ds(vf), np.asarray(vf.labels))}
model = model_io.load_keras(base_run / "disease_classifier.keras")
w0 = [w.copy() for w in model.get_weights()]


def evaluate():
    out = {}
    for k, (d, y) in sets.items():
        p = model.predict(d, verbose=0)
        if k == "field":  # plant given
            mask = np.array([[CROP[j] == CROP[t] for j in range(n)] for t in y])
            p = np.where(mask, p, -1)
        pred = p.argmax(1)
        rec = {names[c]: float(np.mean(pred[y == c] == c)) for c in sorted(set(y.tolist()))}
        out[k] = {"acc": float(np.mean(pred == y)), "per_class": rec, "n": {names[c]: int(np.sum(y == c)) for c in sorted(set(y.tolist()))},
                  "balanced": float(np.mean(list(rec.values())))}
    return out


def guards(r, ref):
    """Class guards: clean no class > 1 pt lower; phone no class collapsing (> 7.5 pt, i.e. 6 of its 80 photos);
    field (plant given) no class lower than v4 (classes with >= 10 valid photos).
    Overall: clean >= 97.6%, phone at most 1 pt under v4 (real photos are the target; phone-style is a synthetic stand-in)."""
    fails = []
    for c, v in r["clean"]["per_class"].items():
        if v < ref["clean"]["per_class"][c] - 0.01:
            fails.append(f"clean {c} {100 * ref['clean']['per_class'][c]:.1f}->{100 * v:.1f}")
    for c, v in r["phone"]["per_class"].items():
        if v < ref["phone"]["per_class"][c] - 0.075:
            fails.append(f"phone {c} {100 * ref['phone']['per_class'][c]:.1f}->{100 * v:.1f}")
    for c, v in r["field"]["per_class"].items():
        if r["field"]["n"][c] >= 10 and v < ref["field"]["per_class"][c]:
            fails.append(f"field {c} {100 * ref['field']['per_class'][c]:.1f}->{100 * v:.1f}")
    overall = []
    if r["clean"]["acc"] < 0.976:
        overall.append("clean overall")
    if r["phone"]["acc"] < ref["phone"]["acc"] - 0.01:
        overall.append("phone overall")
    return fails, overall


print("Scoring v4 (run 2) on the validation photos...", flush=True)
ref = evaluate()
print(f"v4: clean {ref['clean']['acc']:.4f} phone {ref['phone']['acc']:.4f} field bal {ref['field']['balanced']:.4f}", flush=True)
epochs = a.epochs or sorted(int(p.stem.split("_")[1].split(".")[0]) for p in run.glob("epoch_*.weights.h5"))
results = []
for e in epochs:
    model.load_weights(run / f"epoch_{e:02d}.weights.h5")
    w1 = [w.copy() for w in model.get_weights()]
    for al in a.alphas:
        model.set_weights([(1 - al) * x + al * y for x, y in zip(w0, w1)])
        r = evaluate()
        fails, overall = guards(r, ref)
        results.append({"epoch": e, "alpha": al, "clean": r["clean"]["acc"], "phone": r["phone"]["acc"],
                        "field_balanced": r["field"]["balanced"], "field_acc": r["field"]["acc"],
                        "fails": fails, "overall_fails": overall, "detail": r})
        print(f"epoch {e:2d} alpha {al:.2f}: clean {r['clean']['acc']:.4f} phone {r['phone']['acc']:.4f} field bal {r['field']['balanced']:.4f} "
              f"| {len(fails)} class guards failed {overall or ''}", flush=True)
ok = [r for r in results if not r["fails"] and not r["overall_fails"]]
best = max(ok, key=lambda r: r["field_balanced"]) if ok else min(results, key=lambda r: (len(r["fails"]) + 3 * len(r["overall_fails"]), -r["field_balanced"]))
print(f"PICK epoch {best['epoch']} alpha {best['alpha']} (passes all: {bool(ok)}); failing: {best['fails'] + best['overall_fails']}")
model.load_weights(run / f"epoch_{best['epoch']:02d}.weights.h5")
w1 = model.get_weights()
model.set_weights([(1 - best["alpha"]) * x + best["alpha"] * y for x, y in zip(w0, w1)])
model.save_weights(run / "blended.weights.h5")
model.save(run / "disease_classifier.keras")
sample = next(iter(sets["clean"][0]))[:4].numpy()
model_io.export_tflite(model, run / "disease_classifier.tflite", check_images=sample)
(run / "blend_results.json").write_text(json.dumps({"v4": ref, "candidates": results, "pick": {k: best[k] for k in ("epoch", "alpha", "fails", "overall_fails")},
                                                   "all_guards_passed": bool(ok)}, indent=1))
print("wrote", run / "disease_classifier.keras", run / "disease_classifier.tflite")
