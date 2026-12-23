"""Run 3: fine-tune with REAL field photos mixed into the run-2 recipe.

Same as train_realworld.py (phone-camera augmentation of the training photos), plus:
  --field-train CSV (path,class): real field photos from sources kept apart from the real-world test set
  --field-share: share of each batch drawn from those photos (they get light augmentation + camera effects)
  --field-valid CSV: real photos used to pick the best epoch (never the test photos)
Selection: score = field-valid accuracy + phone-style valid accuracy, with clean valid kept within --clean-floor-gap.

(Original description of the run-2 recipe follows.)
Fine-tune the current disease model so it copes better with real phone photos.

    python Codes/train_realworld.py --base-run models/runs/disease_20261214-0358 \
        --data ~/UrbanAgriCare_local/Datasets_v3 --rw ~/UrbanAgriCare_local/realworld --stop-at 19:48

It starts from the current model (not from scratch) and keeps training on the
same training photos, but now with "phone camera" augmentation:
  * plain-background leaves are cut out and put on busy backgrounds (objects,
    soil, table, skin), smaller in the frame and rotated
  * stronger light changes, warm/cool colour casts, saturation, shadows
  * blur, sensor noise and JPEG compression
About 1 photo in 4 is left nearly clean, so the model keeps what it knows.

The current model's files are only read. Everything goes to a new folder
models/runs/disease_rw_<date-time>/ in the same layout as train.py, so the
usual scripts (evaluate.py, openset.py, build_decision.py) work on it.

--stop-at HH:MM stops cleanly at that local time (best weights kept and exported).
--resume <run folder> continues an earlier, stopped run.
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
ap.add_argument("--base-run", required=True, help="run folder of the current model (read only)")
ap.add_argument("--data", required=True)
ap.add_argument("--rw", required=True, help="folder written by rw_prepare.py")
ap.add_argument("--out", default=None)
ap.add_argument("--resume", default=None, help="run folder of a stopped run to continue")
ap.add_argument("--epochs", type=int, default=12, help="max short epochs (see --steps)")
ap.add_argument("--steps", type=int, default=250, help="batches per short epoch (checkpoint after each)")
ap.add_argument("--lr", type=float, default=4e-5)
ap.add_argument("--unfreeze", type=int, default=60)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--composite", type=float, default=0.6, help="chance a masked photo gets a new background")
ap.add_argument("--valid-per-class", type=int, default=60, help="clean validation photos per class (0 = all)")
ap.add_argument("--clean-share", type=float, default=0.25, help="share of photos kept free of camera effects")
ap.add_argument("--init-weights", default=None, help="start from these weights (e.g. an earlier run's best.weights.h5)")
ap.add_argument("--clean-floor-gap", type=float, default=None,
                help="keep only epochs whose clean validation accuracy is at most this far below the base "
                     "model's (e.g. 0.007); among those, pick the best phone-style accuracy")
ap.add_argument("--patience", type=int, default=4)
ap.add_argument("--field-train", required=True)
ap.add_argument("--field-valid", required=True)
ap.add_argument("--field-share", type=float, default=0.35)
ap.add_argument("--base-keras", default=None, help="start from this .keras model (default: base-run/disease_classifier.keras)")
ap.add_argument("--stop-at", default=None, help="local time HH:MM to stop cleanly")
ap.add_argument("--quick", action="store_true", help="smoke test: few photos, 2 tiny epochs")
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--healthy-boost", type=float, default=1.5)
ap.add_argument("--free", action="store_true", help="constant learning rate, no early stop; weights of every epoch are kept "
                "(epoch_NN.weights.h5) for blending with the starting model afterwards (rw3_blend.py)")
ap.add_argument("--phone-gap", type=float, default=0.01, help="phone-style valid may fall at most this far below the start")
args = ap.parse_args()

import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

import model_io  # noqa: E402

tf.get_logger().setLevel("ERROR")
tf.keras.utils.set_random_seed(args.seed)
AUTOTUNE = tf.data.AUTOTUNE
data_dir, rw_dir, base_run = Path(args.data).expanduser(), Path(args.rw).expanduser(), Path(args.base_run)

deadline = None
if args.stop_at:
    hh, mm = map(int, args.stop_at.split(":"))
    deadline = datetime.now().replace(hour=hh, minute=mm, second=0, microsecond=0).timestamp()
    if deadline < time.time():
        sys.exit(f"--stop-at {args.stop_at} is already past")

class_names = json.loads((base_run / "disease_class_names.json").read_text(encoding="utf-8"))
if class_names != ac.class_names_for("disease", data_dir):
    sys.exit("The base model's classes don't match the dataset's classes.")
n_classes = len(class_names)

if args.resume:
    run_dir = Path(args.resume)
else:
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    run_dir = Path(args.out) if args.out else ac.MODELS_DIR / "runs" / f"disease_rw3_{stamp}{'_quick' if args.quick else ''}"
run_dir.mkdir(parents=True, exist_ok=True)

limit = 6 if args.quick else 0
train_files = ac.limit_split(ac.list_split(data_dir, "train", "disease"), limit, args.seed)
valid_clean = ac.limit_split(ac.list_split(data_dir, "valid", "disease"), limit or args.valid_per_class, 3)
valid_phone = ac.limit_split(ac.list_folder(rw_dir / "phone_style" / "valid", "disease", data_dir), limit, 3)

import csv as _csv


def read_field(path):
    rows = list(_csv.DictReader(open(Path(path).expanduser(), encoding="utf-8")))
    idx = {c: i for i, c in enumerate(class_names)}
    rows = [r for r in rows if r["class"] in idx]
    return ac.Split([str(Path(r["path"]).expanduser()) for r in rows], [idx[r["class"]] for r in rows],
                    [r["source"] for r in rows], [r["class"] for r in rows])


field_train, field_valid = read_field(args.field_train), read_field(args.field_valid)
if args.quick:
    field_train = ac.limit_split(field_train, 6, args.seed)
    field_valid = ac.limit_split(field_valid, 3, 3)
print(f"Field photos: {len(field_train.paths)} train, {len(field_valid.paths)} valid")
masks = json.loads((rw_dir / "masks_index.json").read_text(encoding="utf-8"))
mask_paths = [masks.get(str(Path(p).relative_to(data_dir)), "") for p in train_files.paths]
backgrounds = sorted(str(p) for p in (rw_dir / "backgrounds" / "train").glob("*.jpg"))
if not backgrounds:
    sys.exit("No training backgrounds; run rw_prepare.py first.")

counts = np.bincount(train_files.labels, minlength=n_classes)
class_weights = (len(train_files.labels) / (n_classes * np.maximum(counts, 1))).clip(max=10.0)
class_weights = class_weights / class_weights[train_files.labels].mean()

print(f"Start: {base_run.name} -> {run_dir}")
print(f"Train photos: {len(train_files.paths)} ({sum(1 for m in mask_paths if m)} with a leaf mask), "
      f"backgrounds: {len(backgrounds)}")
print(f"Validation: {len(valid_clean.paths)} clean + {len(valid_phone.paths)} phone-style")
print(f"TensorFlow {tf.__version__}, GPU: {bool(tf.config.list_physical_devices('GPU'))}", flush=True)

SIZE = ac.IMAGE_SIZE
plain_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.25, fill_mode="reflect"),
    tf.keras.layers.RandomZoom(height_factor=(-0.25, 0.3), fill_mode="reflect"),
    tf.keras.layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
])
# Image and mask move together (4 channels); empty corners become background.
leaf_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.5, fill_mode="constant"),
    tf.keras.layers.RandomZoom(height_factor=(-0.1, 0.6), fill_mode="constant"),
    tf.keras.layers.RandomTranslation(0.15, 0.15, fill_mode="constant"),
])
bg_tensor = tf.constant(backgrounds)


def load_background():
    i = tf.random.uniform([], 0, len(backgrounds), dtype=tf.int32)
    img = tf.io.decode_jpeg(tf.io.read_file(bg_tensor[i]), channels=3)
    img = tf.image.random_flip_left_right(img)
    shape = tf.shape(img)
    side = tf.minimum(shape[0], shape[1])
    crop = tf.cast(tf.cast(side, tf.float32) * tf.random.uniform([], 0.6, 1.0), tf.int32)
    img = tf.image.random_crop(img, tf.stack([crop, crop, 3]))
    return tf.image.resize(tf.cast(img, tf.float32), SIZE, antialias=True)


def gaussian_blur(img, sigma):
    r = tf.range(-3, 4, dtype=tf.float32)
    k = tf.exp(-(r ** 2) / (2 * sigma ** 2))
    k = k / tf.reduce_sum(k)
    kx = tf.tile(tf.reshape(k, [1, 7, 1, 1]), [1, 1, 3, 1])
    ky = tf.tile(tf.reshape(k, [7, 1, 1, 1]), [1, 1, 3, 1])
    x = tf.nn.depthwise_conv2d(img[None], kx, [1, 1, 1, 1], "SAME")
    return tf.nn.depthwise_conv2d(x, ky, [1, 1, 1, 1], "SAME")[0]


def photometric(x):
    """x: 224x224x3 float 0..255 -> same, with phone-camera problems."""
    u = lambda lo, hi: tf.random.uniform([], lo, hi)  # noqa: E731
    p = lambda: tf.random.uniform([])  # noqa: E731
    x = x * u(0.6, 1.35)
    x = 255.0 * tf.pow(tf.clip_by_value(x, 0, 255) / 255.0, u(0.75, 1.35))
    warm = u(-0.15, 0.15)
    x = x * tf.stack([1 + warm, 1.0, 1 - warm]) * tf.random.uniform([3], 0.95, 1.05)
    grey = tf.reduce_mean(x, -1, keepdims=True)
    x = grey + (x - grey) * u(0.65, 1.35)
    x = tf.image.adjust_contrast(x, u(0.7, 1.3))
    # Shadow over part of the photo.
    yy, xx = tf.meshgrid(tf.linspace(-1.0, 1.0, SIZE[0]), tf.linspace(-1.0, 1.0, SIZE[1]), indexing="ij")
    a = u(0, 6.283)
    side = tf.cast(tf.cos(a) * xx + tf.sin(a) * yy > u(-0.3, 0.3), tf.float32)[..., None]
    x = tf.cond(p() < 0.3, lambda: x * (1 - side * u(0.25, 0.55)), lambda: x)
    x = tf.clip_by_value(x, 0, 255)
    x = tf.cond(p() < 0.35, lambda: gaussian_blur(x, u(0.6, 2.0)), lambda: x)
    x = tf.cond(p() < 0.3, lambda: x + tf.random.normal(tf.shape(x), 0, u(2, 9)), lambda: x)
    x = tf.clip_by_value(x, 0, 255)
    x = tf.cond(p() < 0.5,
                lambda: tf.cast(tf.image.adjust_jpeg_quality(tf.cast(x, tf.uint8), tf.random.uniform([], 35, 90, tf.int32)), tf.float32),
                lambda: x)
    x.set_shape((*SIZE, 3))
    return x


def train_example(path, mask_path, label):
    img = ac.tf_load_image(path)
    has_mask = tf.strings.length(mask_path) > 0

    def with_new_background():
        m = tf.io.decode_png(tf.io.read_file(mask_path), channels=1)
        m = tf.image.resize(tf.cast(m, tf.float32), SIZE)
        both = leaf_aug(tf.concat([img, m], -1)[None], training=True)[0]
        leaf, m2 = both[..., :3], both[..., 3:] / 255.0
        m2 = tf.nn.avg_pool2d(m2[None], 3, 1, "SAME")[0]  # soft edge
        return leaf * m2 + load_background() * (1 - m2)

    def plain():
        return plain_aug(img[None], training=True)[0]

    r = tf.random.uniform([])
    x = tf.cond(tf.logical_and(has_mask, r < args.composite), with_new_background, plain)
    x = tf.clip_by_value(x, 0, 255)
    x.set_shape((*SIZE, 3))
    # ~1 in 4 photos stay (nearly) clean so the model keeps its lab-photo accuracy.
    x = tf.cond(tf.random.uniform([]) < 1.0 - args.clean_share, lambda: photometric(x), lambda: x)
    return x, label


w_const = tf.constant(class_weights, tf.float32)


def finish_train(x, y):
    return ac.scale_pixels(x), tf.one_hot(y, n_classes), tf.gather(w_const, y)


base_train = (tf.data.Dataset.from_tensor_slices((train_files.paths, mask_paths, np.asarray(train_files.labels, np.int32)))
              .shuffle(len(train_files.paths), seed=args.seed, reshuffle_each_iteration=True).repeat()
              .map(train_example, num_parallel_calls=AUTOTUNE))

# Field photos: balanced over classes (classes with few photos are repeated more), light geometry + camera effects.
f_counts = np.bincount(field_train.labels, minlength=n_classes)
# Each class gets a share in proportion to min(photos, 150): balanced, but a class with 5 photos is not repeated 30x.
# Healthy leaves of every crop get 1.5x that share (the owner: "healthy must not be called diseased").
HEALTHY = {i for i, c in enumerate(class_names) if "healthy" in c.lower()}
f_weight = np.array([min(f_counts[y], 150) / f_counts[y] * (args.healthy_boost if y in HEALTHY else 1.0)
                     for y in field_train.labels], dtype=np.float64)
f_weight = f_weight / f_weight.sum()
f_order = np.random.default_rng(args.seed).choice(len(field_train.paths), size=400000, p=f_weight)


def field_example(path, label):
    img = ac.tf_load_image(path)
    x = plain_aug(img[None], training=True)[0]
    x = tf.clip_by_value(x, 0, 255)
    x = tf.cond(tf.random.uniform([]) < 0.5, lambda: photometric(x), lambda: x)
    x.set_shape((*SIZE, 3))
    return x, label


field_ds = (tf.data.Dataset.from_tensor_slices((np.asarray(field_train.paths)[f_order], np.asarray(field_train.labels, np.int32)[f_order]))
            .map(field_example, num_parallel_calls=AUTOTUNE))
train_ds = (tf.data.Dataset.sample_from_datasets([base_train, field_ds], weights=[1 - args.field_share, args.field_share], seed=args.seed)
            .batch(args.batch).map(finish_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE))


def valid_dataset(split: ac.Split):
    ds = tf.data.Dataset.from_tensor_slices((split.paths, np.asarray(split.labels, np.int32)))
    ds = ds.map(lambda p, y: (ac.scale_pixels(ac.tf_load_image(p)), tf.one_hot(y, n_classes)), num_parallel_calls=AUTOTUNE)
    return ds.batch(args.batch).prefetch(AUTOTUNE)


valid_ds = valid_dataset(ac.Split(valid_clean.paths + valid_phone.paths, valid_clean.labels + valid_phone.labels))
valid_clean_ds, valid_phone_ds = valid_dataset(valid_clean), valid_dataset(valid_phone)
valid_field_ds = valid_dataset(field_valid)

# Start from the current model.
model = model_io.load_keras(Path(args.base_keras) if args.base_keras else base_run / "disease_classifier.keras")
base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
base.trainable = True
for layer in base.layers[:-args.unfreeze]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
best_w, last_w = run_dir / "best.weights.h5", run_dir / "last.weights.h5"
state_file = run_dir / "resume_state.json"
start_epoch, best_val = 0, None
clean_floor = None
if args.clean_floor_gap is not None:
    model.compile(metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")], loss="categorical_crossentropy")
    base_clean = float(model.evaluate(valid_clean_ds, verbose=0, return_dict=True)["accuracy"])
    clean_floor = base_clean - args.clean_floor_gap
    print(f"Base model clean validation accuracy {base_clean:.4f}; epochs below {clean_floor:.4f} are not kept", flush=True)
if args.init_weights and not args.resume:
    model.load_weights(args.init_weights)
    print(f"Starting from weights {args.init_weights}")
if args.resume and last_w.exists():
    model.load_weights(last_w)
    st = json.loads(state_file.read_text())
    start_epoch, best_val = st["epoch"], st["best_val"]
    print(f"Resuming after epoch {start_epoch} (best validation {best_val:.4f})")

model.compile(optimizer=tf.keras.optimizers.Adam(args.lr),
              loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
              metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")])

CROP_OF = [("Rice" if not any(c.startswith(x) for x in ("Chilli", "Pepper", "Potato", "Tomato")) else c.split("_")[0]) for c in class_names]
fv_y = np.asarray(field_valid.labels)
fv_present = sorted(set(fv_y.tolist()))
phone_floor = None


def field_stats(m):
    """Per-class recall on field validation, plant given (only that crop's classes compete, like the app)."""
    probs = m.predict(valid_field_ds, verbose=0)
    pred = []
    for pr, y in zip(probs, fv_y):
        keep = np.array([CROP_OF[j] == CROP_OF[y] for j in range(n_classes)])
        pred.append(int(np.argmax(np.where(keep, pr, -1))))
    pred = np.asarray(pred)
    rec = {k: float(np.mean(pred[fv_y == k] == k)) for k in fv_present}
    bal = float(np.mean(list(rec.values())))
    healthy = [rec[k] for k in fv_present if k in HEALTHY]
    disease = [rec[k] for k in fv_present if k not in HEALTHY]
    return bal, float(np.mean(healthy)), float(np.mean(disease)), float(np.mean(pred == fv_y))


def score_model(m):
    """Selection score: field validation (balanced per class, plant given; healthy and diseased both count) and
    phone-style validation; heavy penalties below the clean floor or more than --phone-gap below the start on phone."""
    global last_field, phone_floor
    c = float(m.evaluate(valid_clean_ds, verbose=0, return_dict=True)["accuracy"])
    p = float(m.evaluate(valid_phone_ds, verbose=0, return_dict=True)["accuracy"])
    bal, h, d, acc = field_stats(m)
    if phone_floor is None:
        phone_floor = p - args.phone_gap
    last_field = f"bal {bal:.4f} healthy {h:.4f} diseased {d:.4f} plain {acc:.4f}"
    s = (0.4 * bal + 0.15 * h + 0.15 * d + 0.3 * p
         - (5.0 * max(0.0, clean_floor - c) if clean_floor is not None else 0.0) - 5.0 * max(0.0, phone_floor - p))
    return s, c, p


last_field = None


if best_val is None:
    print("Scoring the starting model on the validation photos...", flush=True)
    best_val, c, p = score_model(model)
    model.save_weights(best_w)
    print(f"Starting model: score {best_val:.4f} (clean valid {c:.4f}, phone-style valid {p:.4f}, field valid {last_field})", flush=True)


class Keeper(tf.keras.callbacks.Callback):
    """Save best + last weights each short epoch; stop at the deadline or when stuck."""

    def __init__(self):
        super().__init__()
        self.wait, self.epoch_seconds = 0, None

    def on_epoch_begin(self, epoch, logs=None):
        self.t = time.time()

    def on_epoch_end(self, epoch, logs=None):
        global best_val
        acc, c, p = score_model(self.model)
        self.epoch_seconds = time.time() - self.t
        print(f"  epoch {epoch + 1}: score {acc:.4f} (clean valid {c:.4f}, phone-style valid {p:.4f}, field valid {last_field})", flush=True)
        self.model.save_weights(last_w)
        if args.free:
            self.model.save_weights(run_dir / f"epoch_{epoch + 1:02d}.weights.h5")
            state_file.write_text(json.dumps({"epoch": epoch + 1, "best_val": best_val}))
            return
        if acc > best_val:
            best_val, self.wait = acc, 0
            self.model.save_weights(best_w)
            print(f"  new best {acc:.4f}", flush=True)
        else:
            self.wait += 1
            if self.wait % 2 == 0:  # learning rate down after 2 epochs without a better score
                lr = float(self.model.optimizer.learning_rate.numpy()) * 0.3
                self.model.optimizer.learning_rate.assign(max(lr, 1e-7))
                print(f"  learning rate -> {max(lr, 1e-7):.1e}")
        state_file.write_text(json.dumps({"epoch": epoch + 1, "best_val": best_val}))
        if self.wait >= args.patience:
            print("No improvement for a while: stopping.")
            self.model.stop_training = True
        # Leave room for export (~2 min) before the deadline.
        if deadline and time.time() + self.epoch_seconds + 150 > deadline:
            print("Stopping now to finish before --stop-at.")
            self.model.stop_training = True


t0 = time.time()
epochs = 2 if args.quick else args.epochs
steps = 3 if args.quick else args.steps
if start_epoch < epochs:
    hist = model.fit(train_ds, epochs=epochs, initial_epoch=start_epoch, steps_per_epoch=steps, verbose=2,
                     callbacks=[Keeper(), tf.keras.callbacks.CSVLogger(run_dir / "training_log.csv", append=True)])
minutes = (time.time() - t0) / 60

model.load_weights(best_w)
model.save(run_dir / "disease_classifier.keras")
ac.write_json(run_dir / "disease_class_names.json", class_names)
ac.write_json(run_dir / "class_names.json", class_names)
sample = next(iter(valid_ds))[0][:4].numpy()
export = model_io.export_tflite(model, run_dir / "disease_classifier.tflite", check_images=sample)
print(f"Exported {export['path']} ({export['kb']} KB)")
ac.write_json(run_dir / "metadata.json", {
    "task": "disease",
    "created": datetime.now().isoformat(timespec="seconds"),
    "training_minutes": round(minutes, 1),
    "started_from": str(base_run),
    "classes": class_names,
    "best_selection_score": best_val,
    "clean_floor": clean_floor,
    "input": "float32 [1,224,224,3], RGB, bilinear resize, x/127.5-1 (backend PREPROCESSING=mobilenet_v2)",
    "backend_files": ["disease_classifier.tflite", "disease_class_names.json"],
    "args": vars(args),
    "versions": {"python": platform.python_version(), "tensorflow": tf.__version__},
})
print(f"DONE in {minutes:.0f} min: {run_dir}")
