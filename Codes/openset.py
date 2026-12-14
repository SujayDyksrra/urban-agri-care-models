"""Open-set check: flag leaves that belong to none of the disease model's classes.

    python Codes/openset.py models/runs/<disease run> --unseen <folder> [--unseen <folder> ...]

A softmax model always names one of its classes. This adds a distance check on
the model's own features (the 1280 numbers after MobileNetV2's pooling layer):

  1. Centroids: the average feature vector of each class, from TRAINING photos.
  2. Thresholds: for each class, the distance from its centroid within which
     --keep (default 95%) of that class's VALIDATION photos fall.
  3. A new photo is "not one of our supported leaves" when its distance to the
     centroid of the class the model predicts is beyond that class's threshold.

It reports, on photos never used to set anything:
  * supported test photos wrongly flagged (should be about 100 - keep %)
  * each --unseen folder (leaves of other plants, objects, ...) correctly flagged

It writes, into the run folder, openset.json (centroids, thresholds) and
disease_openset.tflite, a copy of the model with two outputs: the class
probabilities and the feature vector, so the backend can do the same check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import agri_common as ac

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run_dir")
ap.add_argument("--data", default=str(ac.DEFAULT_DATA_DIR))
ap.add_argument("--unseen", action="append", default=[], help="folder of photos the model must flag (repeatable)")
ap.add_argument("--keep", type=float, default=0.95, help="share of supported validation photos to accept")
ap.add_argument("--per-class", type=int, default=300, help="training photos per class for the centroids")
ap.add_argument("--unseen-limit", type=int, default=3000, help="at most this many photos per --unseen folder")
args = ap.parse_args()

import tensorflow as tf  # noqa: E402
import model_io  # noqa: E402

run = Path(args.run_dir)
data_dir = Path(args.data).expanduser()
names = json.loads((run / "disease_class_names.json").read_text())
model = model_io.load_keras(run / "disease_classifier.keras")
two = tf.keras.Model(model.inputs, [model.outputs[0], model.get_layer("pool").output])


def features(paths: list[str]):
    probs, feats = [], []
    for i in range(0, len(paths), 32):
        x = np.stack([ac.scale_pixels(ac.load_image_pil(p)) for p in paths[i:i + 32]])
        p, f = two.predict(x, verbose=0)
        probs.append(p)
        feats.append(f)
    f = np.concatenate(feats)
    return np.concatenate(probs), f / np.linalg.norm(f, axis=1, keepdims=True)


def sample(split: str, per_class: int | None):
    s = ac.list_split(data_dir, split, "disease")
    rng = np.random.default_rng(0)
    keep = []
    for k in range(len(names)):
        idx = [i for i, l in enumerate(s.labels) if l == k]
        if per_class and len(idx) > per_class:
            idx = list(rng.choice(idx, per_class, replace=False))
        keep += idx
    return [s.paths[i] for i in keep], np.array([s.labels[i] for i in keep])


print("Features of training photos (centroids)...")
tr_paths, tr_y = sample("train", args.per_class)
_, tr_f = features(tr_paths)
centroids = np.stack([tr_f[tr_y == k].mean(0) for k in range(len(names))])
centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)


def distance(probs, feats):
    pred = probs.argmax(1)
    return pred, 1.0 - np.sum(feats * centroids[pred], axis=1)  # cosine distance to the predicted class


print("Features of validation photos (thresholds)...")
va_paths, va_y = sample("valid", None)
va_p, va_f = features(va_paths)
va_pred, va_d = distance(va_p, va_f)


def thresholds_at(keep):
    return np.array([np.quantile(va_d[va_pred == k], keep) if (va_pred == k).sum() >= 5
                     else np.quantile(va_d, keep) for k in range(len(names))])


thresholds = thresholds_at(args.keep)
OPTION_KEEPS = sorted({args.keep, 0.95, 0.98, 0.99, 0.995})
unseen_d = {}

print("Features of test photos (evaluation)...")
te_paths, te_y = sample("test", None)
te_p, te_f = features(te_paths)
te_pred, te_d = distance(te_p, te_f)
te_flag = te_d > thresholds[te_pred]
lines = [f"Model: {run}", f"Accept zone per class: {args.keep:.0%} of validation photos", "",
         f"Supported test photos ({len(te_y)}): {te_flag.mean():.2%} wrongly flagged as 'not supported'",
         f"  accuracy of the photos it accepts: {np.mean(te_pred[~te_flag] == te_y[~te_flag]):.2%} "
         f"(all photos: {np.mean(te_pred == te_y):.2%})"]
results = {"supported_test_flagged": float(te_flag.mean())}
for folder in args.unseen:
    paths = sorted(str(p) for p in Path(folder).expanduser().rglob("*") if ac.is_image(p))
    np.random.default_rng(1).shuffle(paths)
    paths = paths[:args.unseen_limit]
    if not paths:
        continue
    p, f = features(paths)
    pred, d = distance(p, f)
    flagged = float(np.mean(d > thresholds[pred]))
    results[f"unseen:{folder}"] = flagged
    unseen_d[folder] = (pred, d)
    lines.append(f"Unseen photos in {folder} ({len(paths)}): {flagged:.2%} correctly flagged as 'not supported'")
# The same check at other accept zones (the backend picks one; each is set on validation only).
options = []
lines.append("")
lines.append("Other accept zones (test leaves wrongly flagged / unseen photos correctly flagged):")
for keep in OPTION_KEEPS:
    thr = thresholds_at(keep)
    opt = {"keep": keep, "thresholds": thr.round(6).tolist(),
           "supported_test_flagged": float(np.mean(te_d > thr[te_pred])),
           "unseen": {f: float(np.mean(d > thr[pr])) for f, (pr, d) in unseen_d.items()}}
    options.append(opt)
    lines.append(f"  keep {keep:.3f}: {opt['supported_test_flagged']:.2%} / "
                 + ", ".join(f"{Path(f).name} {v:.2%}" for f, v in opt["unseen"].items()))
report = "\n".join(lines)
print("\n" + report)
(run / "openset_report.txt").write_text(report + "\n", encoding="utf-8")
ac.write_json(run / "openset.json", {
    "method": "cosine distance of the L2-normalised 'pool' features to the predicted class's centroid; "
              "flag 'not supported' when distance > threshold[predicted class]",
    "keep": args.keep, "classes": names, "thresholds": thresholds.round(6).tolist(),
    "centroids": centroids.round(6).tolist(), "results": results, "options": options})

conv = tf.lite.TFLiteConverter.from_keras_model(two)
(run / "disease_openset.tflite").write_bytes(conv.convert())
print(f"Wrote {run / 'openset.json'} and {run / 'disease_openset.tflite'} (outputs: probabilities, features)")
