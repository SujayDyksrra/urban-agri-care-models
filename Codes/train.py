"""Train the Urban Agri-Care leaf models (the fixed, recommended training script).

    python Codes/train.py --task disease      # 29 classes: names the disease, or "healthy"
    python Codes/train.py --task crop         # 5 classes: names the crop (the app's cross-check)

Everything lands in models/runs/<task>_<date-time>/, including the two files
the backend needs (e.g. disease_classifier.tflite + disease_class_names.json).
Nothing that already exists in models/ is overwritten.

What this fixes compared with K-Hai's train_model.py / fine_tune_model.py /
train_crop_model.py:
  1. Shuffling. Those scripts read the folders class by class and shuffled only
     inside a 512-photo window, so each epoch showed one class after another and
     the model ended up favouring the last classes it saw (Tomato_healthy,
     Tomato mosaic virus). That is why test accuracy was stuck at 53-58%. Here
     the whole training set is shuffled every epoch.
  2. Preprocessing matches the backend: same 224x224 bilinear downscale with
     antialiasing (like PIL), same -1..1 scaling, same class order.
  3. Augmentation: random flips, rotations, zoom, shifts, brightness and
     contrast, so the model copes with real phone photos, not just lab shots.
  4. Two stages: train the new top layer on a frozen ImageNet MobileNetV2, then
     fine-tune the last layers of MobileNetV2 with a small learning rate.
  5. Class balance: rare classes get proportionally more weight (capped).
  6. Label smoothing, best-checkpoint keeping, early stopping and learning-rate
     drops, so you don't have to guess the number of epochs.
  7. Exports and verifies the .tflite file the backend loads, then scores it on
     the test photos with the backend's own image code.

Useful options (see --help for all):
  --quick                  2-minute smoke test on a few photos per class
  --head-epochs / --fine-epochs   upper limits; early stopping usually ends sooner
  --unfreeze 60            how many MobileNetV2 layers to fine-tune
  --batch 32               lower it (16) if you run out of memory
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import agri_common as ac

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--task", choices=["disease", "crop"], default="disease")
ap.add_argument("--data", default=str(ac.DEFAULT_DATA_DIR), help="Datasets folder (default: <repo>/Datasets)")
ap.add_argument("--out", default=None, help="output folder (default: models/runs/<task>_<date-time>)")
ap.add_argument("--head-epochs", type=int, default=10, help="max epochs for stage 1 (frozen backbone)")
ap.add_argument("--fine-epochs", type=int, default=25, help="max epochs for stage 2 (fine-tuning)")
ap.add_argument("--unfreeze", type=int, default=60, help="MobileNetV2 layers to fine-tune in stage 2 (of 154)")
ap.add_argument("--head-lr", type=float, default=1e-3)
ap.add_argument("--fine-lr", type=float, default=3e-5)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--patience", type=int, default=5, help="epochs without improvement before stopping a stage")
ap.add_argument("--label-smoothing", type=float, default=0.1)
ap.add_argument("--dropout", type=float, default=0.3)
ap.add_argument("--max-class-weight", type=float, default=10.0, help="cap for rare-class weights; 1 = no balancing")
ap.add_argument("--no-augment", action="store_true", help="turn augmentation off (not recommended)")
ap.add_argument("--limit-per-class", type=int, default=0, help="use at most N photos per class and split (for quick tries)")
ap.add_argument("--weights", default="imagenet", help="'imagenet' (default) or 'none' (only for offline tests)")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--quick", action="store_true", help="smoke test: 8 photos per class, 1+1 epochs")
args = ap.parse_args()
if args.quick:
    args.limit_per_class = args.limit_per_class or 8
    args.head_epochs, args.fine_epochs = 1, 1

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import model_io  # noqa: E402
from evaluate import evaluate  # noqa: E402

tf.get_logger().setLevel("ERROR")
tf.keras.utils.set_random_seed(args.seed)
AUTOTUNE = tf.data.AUTOTUNE
data_dir = Path(args.data).resolve()
if not data_dir.is_dir():
    sys.exit(f"No Datasets folder at {data_dir}. Unzip the datasets there (see README.md), "
             "or pass --data <folder>.")

class_names = ac.class_names_for(args.task, data_dir)
n_classes = len(class_names)
stamp = datetime.now().strftime("%Y%m%d-%H%M")
run_dir = Path(args.out) if args.out else ac.MODELS_DIR / "runs" / f"{args.task}_{stamp}{'_quick' if args.quick else ''}"
run_dir.mkdir(parents=True, exist_ok=True)
tflite_name, names_name = ac.BACKEND_FILES[args.task]


def limited(split):
    return ac.limit_split(ac.list_split(data_dir, split, args.task), args.limit_per_class, args.seed)


train_files, valid_files = limited("train"), limited("valid")
counts = np.bincount(train_files.labels, minlength=n_classes)
if (counts == 0).any():
    sys.exit(f"No training photos for: {[class_names[i] for i in np.where(counts == 0)[0]]}")

# Rare classes count more: weight = N / (classes * count), capped, then scaled so
# the average photo has weight 1 (keeps the learning rate meaning the same).
class_weights = (len(train_files.labels) / (n_classes * counts)).clip(max=args.max_class_weight)
class_weights = class_weights / (class_weights[train_files.labels].mean())

gpus = tf.config.list_physical_devices("GPU")
print(f"\nTask: {args.task} ({n_classes} classes)")
print(f"Photos: {len(train_files.paths)} train, {len(valid_files.paths)} valid")
print(f"TensorFlow {tf.__version__}, GPU: {'yes' if gpus else 'no (CPU only, slower)'}")
print(f"Output folder: {run_dir}\n")

augment = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.25, fill_mode="reflect"),
    tf.keras.layers.RandomZoom(height_factor=(-0.25, 0.1), fill_mode="reflect"),
    tf.keras.layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
    tf.keras.layers.RandomBrightness(0.2, value_range=(0, 255)),
    tf.keras.layers.RandomContrast(0.2),
], name="augmentation")


def make_dataset(files: ac.Split, training: bool):
    ds = tf.data.Dataset.from_tensor_slices((files.paths, np.asarray(files.labels, np.int32)))
    if training:
        # Shuffle the full list of photos (cheap: just file names) every epoch.
        ds = ds.shuffle(len(files.paths), seed=args.seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (ac.tf_load_image(p), y), num_parallel_calls=AUTOTUNE)
    ds = ds.batch(args.batch)
    if training and not args.no_augment:
        ds = ds.map(lambda x, y: (tf.clip_by_value(augment(x, training=True), 0.0, 255.0), y),
                    num_parallel_calls=AUTOTUNE)
    w = tf.constant(class_weights, tf.float32)

    def finish(x, y):
        x = ac.scale_pixels(x)
        y1 = tf.one_hot(y, n_classes)
        return (x, y1, tf.gather(w, y)) if training else (x, y1)

    return ds.map(finish, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)


train_ds = make_dataset(train_files, training=True)
valid_ds = make_dataset(valid_files, training=False)

model, base = model_io.build_model(n_classes, weights=None if args.weights == "none" else args.weights,
                                   dropout=args.dropout)
loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=args.label_smoothing)


def metrics():
    return [tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
            tf.keras.metrics.TopKCategoricalAccuracy(k=3, name="top3")]


best_weights = run_dir / "best.weights.h5"
history = {}
best_val = None


def run_stage(name, epochs, lr):
    global best_val
    model.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss, metrics=metrics())
    cbs = [
        tf.keras.callbacks.ModelCheckpoint(best_weights, monitor="val_accuracy", mode="max",
                                           save_best_only=True, save_weights_only=True,
                                           initial_value_threshold=best_val),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=args.patience),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-7, verbose=1),
        tf.keras.callbacks.CSVLogger(run_dir / "training_log.csv", append=True),
    ]
    print(f"\n=== {name} ===")
    h = model.fit(train_ds, validation_data=valid_ds, epochs=epochs, callbacks=cbs, verbose=2)
    for k, v in h.history.items():
        history.setdefault(k, []).extend(float(x) for x in v)
    history.setdefault("stage", []).extend([name] * len(h.history["loss"]))
    stage_best = max(h.history["val_accuracy"])
    if best_val is None or stage_best > best_val:
        best_val = stage_best
    if best_weights.exists():
        model.load_weights(best_weights)  # continue from (and end with) the best epoch so far
    print(f"Best validation accuracy so far: {best_val:.4f}")


t0 = time.time()
run_stage("Stage 1: train the new top layer (MobileNetV2 frozen)", args.head_epochs, args.head_lr)

base.trainable = True
for layer in base.layers[:-args.unfreeze]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False  # keep ImageNet statistics; standard for small datasets
run_stage(f"Stage 2: fine-tune the last {args.unfreeze} MobileNetV2 layers", args.fine_epochs, args.fine_lr)
minutes = (time.time() - t0) / 60

keras_path = run_dir / f"{args.task}_classifier.keras"
model.save(keras_path)
ac.write_json(run_dir / names_name, class_names)
if args.task == "disease":
    ac.write_json(run_dir / "class_names.json", class_names)  # same content, K-Hai's file name
ac.write_json(run_dir / "history.json", history)

print("\nExporting TensorFlow Lite for the backend...")
sample = next(iter(valid_ds))[0][:4].numpy()
export = model_io.export_tflite(model, run_dir / tflite_name, check_images=sample)
print(f"  {export['path']} ({export['kb']} KB), checked with {export['runtime']}, "
      f"max difference from Keras {export['max_diff']:.1e}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, key in zip(axes, ("accuracy", "loss")):
        ax.plot(history[key], label="train")
        ax.plot(history[f"val_{key}"], label="validation")
        n1 = history["stage"].count(history["stage"][0])
        ax.axvline(n1 - 0.5, color="grey", ls="--", lw=1)
        ax.set_title(key)
        ax.set_xlabel("epoch (dashed line: fine-tuning starts)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "history.png", dpi=120)
except Exception as e:  # plotting is optional
    print(f"(Skipped the training plot: {e})")

print("\nScoring the exported .tflite on the test photos, using the backend's own image code...")
result = evaluate(run_dir / tflite_name, args.task, data_dir, "test", run_dir,
                  limit_per_class=args.limit_per_class, seed=args.seed)

meta = {
    "task": args.task,
    "created": datetime.now().isoformat(timespec="seconds"),
    "training_minutes": round(minutes, 1),
    "classes": class_names,
    "train_photos_per_class": {class_names[i]: int(c) for i, c in enumerate(counts)},
    "class_weights": {class_names[i]: round(float(w), 3) for i, w in enumerate(class_weights)},
    "best_val_accuracy": best_val,
    "test": {k: result[k] for k in ("accuracy", "top3", "macro_f1", "images")},
    "input": "float32 [1,224,224,3], RGB, bilinear resize, x/127.5-1 (backend PREPROCESSING=mobilenet_v2)",
    "backend_files": [tflite_name, names_name],
    "args": vars(args),
    "versions": {"python": platform.python_version(), "tensorflow": tf.__version__,
                 "keras": tf.keras.__version__ if hasattr(tf.keras, "__version__") else "?"},
}
ac.write_json(run_dir / "metadata.json", meta)

print("\n" + "=" * 70)
print(f"Done in {minutes:.0f} min. Test accuracy {result['accuracy']:.1%} "
      f"(top-3 {result['top3']:.1%}, macro F1 {result['macro_f1']:.3f}) on {result['images']} photos.")
print(f"Everything is in {run_dir}")
print("To put this model into the app's backend:")
print(f"  python Codes/copy_to_backend.py \"{run_dir}\"")
print("=" * 70)
