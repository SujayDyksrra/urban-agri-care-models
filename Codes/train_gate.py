"""Train the "is this a supported leaf?" gate model (leaf / not_leaf).

    python Codes/train_gate.py --negatives ~/UrbanAgriCare_local/negatives

The disease model always picks one of its classes, even for a photo of a phone,
a face or a table. This small model runs first and answers one question: is the
photo a leaf like the ones the disease model knows? If not, the app can say
"Not a supported leaf" instead of naming a disease.

  * leaf:     a balanced sample of the leaf photos in Datasets/ (same train/valid/test
              splits as the disease model, so no test photo was seen in training)
  * not_leaf: everything in --negatives (any folder layout, e.g. Caltech-101's
              101_ObjectCategories/<category>/*.jpg), minus plant-like categories,
              split 70/15/15 per category with a fixed seed

Same design, input and preprocessing as the other models (MobileNetV2, 224x224,
-1..1), so the backend can run it the same way. Writes models/runs/gate_<time>/
with gate_classifier.tflite, gate_names.json, test_report.txt and metadata.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import agri_common as ac

# Caltech-101 categories left out of not_leaf: plants, insects usually photographed on
# leaves, random web images, and Faces_easy (crops of the same photos as Faces).
PLANT_LIKE = {"bonsai", "lotus", "sunflower", "water_lilly", "strawberry", "joshua_tree", "BACKGROUND_Google",
              "butterfly", "dragonfly", "mayfly", "Faces_easy"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", default=str(ac.DEFAULT_DATA_DIR), help="the leaf Datasets folder")
ap.add_argument("--negatives", required=True, help="folder of non-leaf photos (sub-folders = categories)")
ap.add_argument("--other-leaves", default=None,
                help="optional folder of leaves of plants the app does NOT support (sub-folders = plants); "
                     "adds a third class, other_plant_leaf")
ap.add_argument("--other-per-plant", type=int, default=400, help="at most this many photos per other plant")
ap.add_argument("--exclude", action="append", default=[], help="extra negative categories to leave out")
ap.add_argument("--leaf-per-class", type=int, default=150, help="leaf training photos per disease class")
ap.add_argument("--out", default=None)
ap.add_argument("--head-epochs", type=int, default=6)
ap.add_argument("--fine-epochs", type=int, default=6)
ap.add_argument("--unfreeze", type=int, default=30)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--quick", action="store_true", help="tiny run to check the script works")
args = ap.parse_args()

import tensorflow as tf  # noqa: E402
import model_io  # noqa: E402

tf.get_logger().setLevel("ERROR")
tf.keras.utils.set_random_seed(args.seed)
AUTOTUNE = tf.data.AUTOTUNE
data_dir = Path(args.data).expanduser().resolve()
neg_dir = Path(args.negatives).expanduser().resolve()
if not neg_dir.is_dir():
    sys.exit(f"No negatives folder at {neg_dir}")
if args.quick:
    args.leaf_per_class, args.head_epochs, args.fine_epochs = 6, 1, 1
run_dir = Path(args.out) if args.out else ac.MODELS_DIR / "runs" / f"gate_{datetime.now():%Y%m%d-%H%M}"
run_dir.mkdir(parents=True, exist_ok=True)
rng = random.Random(args.seed)


# ---- leaf photos: per split, a balanced sample per disease class
def leaf_sample(split: str, per_class: int) -> list[str]:
    s = ac.list_split(data_dir, split, "disease")
    by_class: dict[str, list[str]] = {}
    for p, d in zip(s.paths, s.disease):
        by_class.setdefault(d, []).append(p)
    out = []
    for d in sorted(by_class):
        ps = sorted(by_class[d])
        rng.shuffle(ps)
        out += ps[:per_class]
    return out


eval_per_class = max(2, round(args.leaf_per_class * 0.15 / 0.7))
leaf = {"train": leaf_sample("train", args.leaf_per_class),
        "valid": leaf_sample("valid", eval_per_class),
        "test": leaf_sample("test", eval_per_class)}

# ---- non-leaf photos: per category 70/15/15
skip = {c.lower() for c in PLANT_LIKE | set(args.exclude)}
neg = {"train": [], "valid": [], "test": []}
by_cat: dict[str, list[Path]] = {}
for p in sorted(neg_dir.rglob("*")):
    if ac.is_image(p):
        cat = p.parent.name
        if cat.lower() not in skip:
            by_cat.setdefault(cat, []).append(p)
for cat, ps in sorted(by_cat.items()):
    rng.shuffle(ps)
    if args.quick:
        ps = ps[:8]
    n = len(ps)
    n_te, n_va = round(n * 0.15), round(n * 0.15)
    neg["test"] += map(str, ps[:n_te])
    neg["valid"] += map(str, ps[n_te:n_te + n_va])
    neg["train"] += map(str, ps[n_te + n_va:])
if not neg["train"]:
    sys.exit(f"No usable photos in {neg_dir}")


def split_folder(root: Path, per_cat: int) -> dict:
    out = {"train": [], "valid": [], "test": []}
    cats: dict[str, list[Path]] = {}
    for p in sorted(root.rglob("*")):
        if ac.is_image(p):
            cats.setdefault(p.parent.name, []).append(p)
    for cat, ps in sorted(cats.items()):
        rng.shuffle(ps)
        ps = ps[:8 if args.quick else per_cat]
        n = len(ps)
        n_te, n_va = round(n * 0.15), round(n * 0.15)
        out["test"] += map(str, ps[:n_te])
        out["valid"] += map(str, ps[n_te:n_te + n_va])
        out["train"] += map(str, ps[n_te + n_va:])
    return out


# Classes: supported_leaf (0), not_leaf (1) and, with --other-leaves, other_plant_leaf (2)
other = split_folder(Path(args.other_leaves).expanduser(), args.other_per_plant) if args.other_leaves else None
NAMES = ["supported_leaf", "not_leaf"] + (["other_plant_leaf"] if other else [])
groups = [leaf, neg] + ([other] if other else [])
files = {s: (sum((g[s] for g in groups), []), sum(([k] * len(g[s]) for k, g in enumerate(groups)), []))
         for s in ac.SPLITS}
counts = np.bincount(files["train"][1], minlength=len(NAMES))
class_weights = len(files["train"][1]) / (len(NAMES) * counts)
print(f"supported_leaf: {[len(leaf[s]) for s in ac.SPLITS]}  not_leaf: {[len(neg[s]) for s in ac.SPLITS]} "
      + (f"other_plant_leaf: {[len(other[s]) for s in ac.SPLITS]} " if other else "") +
      f"(train/valid/test), {len(by_cat)} non-leaf categories; left out: {sorted(skip)}")

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1, fill_mode="reflect"),
    tf.keras.layers.RandomZoom((-0.2, 0.1), fill_mode="reflect"),
    tf.keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
    tf.keras.layers.RandomContrast(0.2),
])


def make_ds(split, training):
    paths, labels = files[split]
    ds = tf.data.Dataset.from_tensor_slices((paths, np.asarray(labels, np.int32)))
    if training:
        ds = ds.shuffle(len(paths), seed=args.seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (ac.tf_load_image(p), y), num_parallel_calls=AUTOTUNE).batch(args.batch)
    if training:
        ds = ds.map(lambda x, y: (tf.clip_by_value(augment(x, training=True), 0, 255), y), num_parallel_calls=AUTOTUNE)
    w = tf.constant(class_weights, tf.float32)

    def finish(x, y):
        y1 = tf.one_hot(y, len(NAMES))
        x = ac.scale_pixels(x)
        return (x, y1, tf.gather(w, y)) if training else (x, y1)
    return ds.map(finish, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


train_ds, valid_ds = make_ds("train", True), make_ds("valid", False)
model, base = model_io.build_model(len(NAMES))
best = run_dir / "best.weights.h5"
best_val = None
t0 = time.time()


def stage(epochs, lr):
    global best_val
    model.compile(tf.keras.optimizers.Adam(lr), tf.keras.losses.CategoricalCrossentropy(),
                  metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")])
    h = model.fit(train_ds, validation_data=valid_ds, epochs=epochs, verbose=2, callbacks=[
        tf.keras.callbacks.ModelCheckpoint(best, monitor="val_accuracy", mode="max", save_best_only=True,
                                           save_weights_only=True, initial_value_threshold=best_val),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=args.patience),
        tf.keras.callbacks.CSVLogger(run_dir / "training_log.csv", append=True)])
    best_val = max(best_val or 0, max(h.history["val_accuracy"]))
    if best.exists():
        model.load_weights(best)


stage(args.head_epochs, 1e-3)
base.trainable = True
for layer in base.layers[:-args.unfreeze]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
stage(args.fine_epochs, 1e-5)
minutes = (time.time() - t0) / 60

model.save(run_dir / "gate_classifier.keras")
ac.write_json(run_dir / "gate_names.json", NAMES)
sample = next(iter(valid_ds))[0][:4].numpy()
export = model_io.export_tflite(model, run_dir / "gate_classifier.tflite", check_images=sample)

# ---- test with the backend's own image code, on the exported .tflite
pred = model_io.Predictor(run_dir / "gate_classifier.tflite")


def score(split):
    paths, labels = files[split]
    probs = []
    for i in range(0, len(paths), 32):
        probs.append(pred(np.stack([ac.scale_pixels(ac.load_image_pil(p)) for p in paths[i:i + 32]])))
    probs = np.concatenate(probs)
    return np.asarray(labels), 1.0 - probs[:, 0], probs   # P(not a supported leaf)


def rates(y, p_not, thr):
    """Accept as a supported leaf when P(not supported) < thr."""
    sup, unsup = y == 0, y != 0
    false_accept = float(np.mean(p_not[unsup] < thr)) if unsup.any() else 0.0   # other things let through
    false_reject = float(np.mean(p_not[sup] >= thr)) if sup.any() else 0.0      # supported leaves turned away
    acc = float(np.mean((p_not >= thr) == unsup))
    return acc, false_accept, false_reject


yv, pv, _ = score("valid")
# threshold on P(not_leaf), chosen on VALIDATION: the lowest false-accept rate while
# turning away at most 1% of real leaves
cands = sorted(set(np.round(np.linspace(0.05, 0.95, 91), 2)))
ok = [(rates(yv, pv, t)[1], t) for t in cands if rates(yv, pv, t)[2] <= 0.01]
threshold = min(ok)[1] if ok else 0.5
yt, pt, probs_t = score("test")
acc, fa, fr = rates(yt, pt, threshold)
acc5, fa5, fr5 = rates(yt, pt, 0.5)
pred_t = probs_t.argmax(1)
per_class = {NAMES[k]: float(np.mean(pred_t[yt == k] == k)) for k in range(len(NAMES)) if (yt == k).any()}
per_cls_lines = [f"  {n:18s} {r:.2%} of its test photos labelled correctly" for n, r in per_class.items()]
fa_by = {NAMES[k]: float(np.mean(pt[yt == k] < threshold)) for k in range(1, len(NAMES)) if (yt == k).any()}
report = "\n".join([
    f"Gate model: {run_dir / 'gate_classifier.tflite'}",
    "Test photos: " + ", ".join(f"{int((yt == k).sum())} {n}" for k, n in enumerate(NAMES))
    + f" ({len(by_cat)} non-leaf categories)", "",
    f"Threshold on P(not a supported leaf), picked on validation (<= 1% of supported leaves rejected): {threshold:.2f}",
    f"  test accuracy (supported or not): {acc:.2%}",
    f"  false accept rate:  {fa:.2%}  (unsupported photos let through as a supported leaf)",
    *[f"    of which {n}: {r:.2%}" for n, r in fa_by.items()],
    f"  false reject rate:  {fr:.2%}  (supported leaves turned away)", "",
    f"At the plain 0.5 threshold: accuracy {acc5:.2%}, false accept {fa5:.2%}, false reject {fr5:.2%}", "",
    "Per class (top-1 label):", *per_cls_lines,
])
print("\n" + report)
(run_dir / "test_report.txt").write_text(report + "\n", encoding="utf-8")
ac.write_json(run_dir / "metadata.json", {
    "task": "gate", "classes": NAMES, "threshold_not_supported": threshold, "per_class_recall": per_class, "training_minutes": round(minutes, 1),
    "best_val_accuracy": best_val,
    "test": {"accuracy": acc, "false_accept": fa, "false_reject": fr,
             "at_0.5": {"accuracy": acc5, "false_accept": fa5, "false_reject": fr5}},
    "photos": {s: {n: len(g[s]) for n, g in zip(NAMES, groups)} for s in ac.SPLITS},
    "negatives": str(neg_dir), "left_out_categories": sorted(skip),
    "input": "float32 [1,224,224,3], RGB, bilinear resize, x/127.5-1", "args": vars(args)})
try:  # confusion matrix and training curves (optional)
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.zeros((len(NAMES), len(NAMES)), int)
    for t, q in zip(yt, pred_t):
        cm[t, q] += 1
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(NAMES)), NAMES)
    for i in range(len(NAMES)):
        for j in range(len(NAMES)):
            ax.text(j, i, cm[i, j], ha="center", va="center")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Gate model, test photos")
    fig.tight_layout()
    fig.savefig(run_dir / "test_confusion_matrix.png", dpi=150)
    plt.close(fig)
    rows = list(csv.DictReader(open(run_dir / "training_log.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, k in zip(axes, ("accuracy", "loss")):
        ax.plot([float(r[k]) for r in rows], label="train")
        ax.plot([float(r["val_" + k]) for r in rows], label="validation")
        ax.set_title(k)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "history.png", dpi=120)
    plt.close(fig)
except Exception as e:
    print(f"(Skipped the plots: {e})")
print(f"\nDone in {minutes:.0f} min. Everything is in {run_dir}")
