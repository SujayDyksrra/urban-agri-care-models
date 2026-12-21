"""Fine-tune the leaf gate so real phone photos of supported leaves are not turned away.

    python Codes/train_gate_realworld.py --base-run models/runs/gate_20261214-0855 \
        --data ~/UrbanAgriCare_local/Datasets_v3 --rw ~/UrbanAgriCare_local/realworld --out models/runs/gate_rw

It starts from the current gate (only read, never changed) and rebuilds exactly the same
train/valid/test photo lists as train_gate.py (same seed and order), so the scores compare fairly.

  * supported_leaf photos get the "phone camera" treatment of train_realworld.py: plain-background
    leaves cut out and put on busy backgrounds, zoom-out, light, colour casts, shadow, blur, noise, JPEG
  * not_leaf and other_plant_leaf photos get the light/colour/blur/noise/JPEG part only (never composited)

Each short epoch picks its own threshold (--thr-min..0.98, on validation photos) and is scored at it (P(not supported) >= threshold turns a photo away) on:
  clean valid false reject, valid false accept (objects + other plants), phone-style valid false reject.
An epoch can be kept only if clean false reject <= the base gate's + --max-extra and false accept <=
the base gate's + --max-extra; among those, the lowest phone-style false reject wins.
best/last weights and resume_state.json are saved every epoch; --resume continues a stopped run.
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
import realworld as rw

PLANT_LIKE = {"bonsai", "lotus", "sunflower", "water_lilly", "strawberry", "joshua_tree", "BACKGROUND_Google",
              "butterfly", "dragonfly", "mayfly", "Faces_easy"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--base-run", required=True, help="current gate run folder (read only)")
ap.add_argument("--data", required=True)
ap.add_argument("--rw", required=True, help="folder written by rw_prepare.py")
ap.add_argument("--out", required=True)
ap.add_argument("--resume", action="store_true", help="continue the run in --out")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--steps", type=int, default=150, help="batches per short epoch")
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--unfreeze", type=int, default=30)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--composite", type=float, default=0.6, help="chance a masked leaf gets a new background")
ap.add_argument("--clean-share", type=float, default=0.3, help="share of photos kept free of camera effects")
ap.add_argument("--max-extra", type=float, default=0.005, help="allowed rise in clean false reject / false accept")
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--bg-negatives", action="store_true",
                help="also train on the busy backgrounds alone (no leaf) as not_leaf: only those made from the gate's "
                     "own training negatives, plus made-up textures, so no validation/test photo is used")
ap.add_argument("--neg-weight", type=float, default=1.0, help="extra loss weight for not_leaf and other_plant_leaf")
ap.add_argument("--thr-min", type=float, default=0.50, help="lowest threshold the per-epoch search may pick")
ap.add_argument("--quick", action="store_true")
ap.add_argument("--write-test-lists", default=None, metavar="JSON",
                help="only write the gate's test photo lists (same split as training) to this file and stop")
args = ap.parse_args()

base_run = Path(args.base_run)
base_meta = json.loads((base_run / "metadata.json").read_text())
bargs = base_meta["args"]
SEED = bargs["seed"]

import tensorflow as tf  # noqa: E402
import model_io  # noqa: E402

tf.get_logger().setLevel("ERROR")
tf.keras.utils.set_random_seed(SEED)
AUTOTUNE = tf.data.AUTOTUNE
data_dir = Path(args.data).expanduser().resolve()
rw_dir = Path(args.rw).expanduser()
run_dir = Path(args.out)
run_dir.mkdir(parents=True, exist_ok=True)
THR = float(base_meta["threshold_not_supported"])
NAMES = base_meta["classes"]

# ---- the same photo lists as train_gate.py (same rng, same order of calls)
rng = random.Random(SEED)


def leaf_sample(split, per_class):
    s = ac.list_split(data_dir, split, "disease")
    by_class = {}
    for p, d in zip(s.paths, s.disease):
        by_class.setdefault(d, []).append(p)
    out = []
    for d in sorted(by_class):
        ps = sorted(by_class[d])
        rng.shuffle(ps)
        out += ps[:per_class]
    return out


lpc = bargs["leaf_per_class"]
eval_per_class = max(2, round(lpc * 0.15 / 0.7))
leaf = {"train": leaf_sample("train", lpc), "valid": leaf_sample("valid", eval_per_class),
        "test": leaf_sample("test", eval_per_class)}
neg_dir = Path(bargs["negatives"]).expanduser().resolve()
skip = {c.lower() for c in PLANT_LIKE | set(bargs.get("exclude") or [])}
neg = {"train": [], "valid": [], "test": []}
by_cat = {}
for p in sorted(neg_dir.rglob("*")):
    if ac.is_image(p) and p.parent.name.lower() not in skip:
        by_cat.setdefault(p.parent.name, []).append(p)
for cat, ps in sorted(by_cat.items()):
    rng.shuffle(ps)
    n = len(ps)
    n_te, n_va = round(n * 0.15), round(n * 0.15)
    neg["test"] += map(str, ps[:n_te])
    neg["valid"] += map(str, ps[n_te:n_te + n_va])
    neg["train"] += map(str, ps[n_te + n_va:])


def split_folder(root, per_cat):
    out = {"train": [], "valid": [], "test": []}
    cats = {}
    for p in sorted(root.rglob("*")):
        if ac.is_image(p):
            cats.setdefault(p.parent.name, []).append(p)
    for cat, ps in sorted(cats.items()):
        rng.shuffle(ps)
        ps = ps[:per_cat]
        n = len(ps)
        n_te, n_va = round(n * 0.15), round(n * 0.15)
        out["test"] += map(str, ps[:n_te])
        out["valid"] += map(str, ps[n_te:n_te + n_va])
        out["train"] += map(str, ps[n_te + n_va:])
    return out


other = split_folder(Path(bargs["other_leaves"]).expanduser(), bargs["other_per_plant"]) if bargs.get("other_leaves") else None
groups = [leaf, neg] + ([other] if other else [])
files = {s: (sum((g[s] for g in groups), []), sum(([k] * len(g[s]) for k, g in enumerate(groups)), []))
         for s in ac.SPLITS}
check = {s: {n: len(g[s]) for n, g in zip(NAMES, groups)} for s in ac.SPLITS}
if check != base_meta["photos"]:
    sys.exit(f"Photo lists differ from the base gate's: {check} vs {base_meta['photos']}")
if args.write_test_lists:
    tp, tl = files["test"]
    ac.write_json(Path(args.write_test_lists), {n: [q for q, y in zip(tp, tl) if y == k] for k, n in enumerate(NAMES)})
    sys.exit(f"Wrote the test lists to {args.write_test_lists}")
phone_valid = ac.list_folder(rw_dir / "phone_style" / "valid", "disease", data_dir).paths
phone_test = ac.list_folder(rw_dir / "phone_style" / "test", "disease", data_dir).paths
if args.quick:
    for s in ac.SPLITS:
        files[s] = (files[s][0][::40], files[s][1][::40])
    phone_valid, phone_test = phone_valid[::40], phone_test[::40]

masks = json.loads((rw_dir / "masks_index.json").read_text(encoding="utf-8"))


def mask_of(p):
    try:
        return masks.get(str(Path(p).resolve().relative_to(data_dir)), "")
    except ValueError:
        return ""


train_paths, train_labels = files["train"]
if args.bg_negatives:
    own = set()
    for q, y in zip(train_paths, train_labels):
        if y == 1:
            for s in {q, str(Path(q).resolve())}:
                own.add(f"obj_{rw.stable_hash(s):08x}.jpg")
    bg_neg = sorted(str(b) for b in (rw_dir / "backgrounds" / "train").glob("*.jpg")
                    if b.name in own or b.name.startswith("tex_"))
    n_obj = sum(1 for b in bg_neg if Path(b).name.startswith("obj_"))
    print(f"Background-only not_leaf examples: {len(bg_neg)} ({n_obj} from the gate's training objects, "
          f"{len(bg_neg) - n_obj} textures)", flush=True)
    train_paths, train_labels = list(train_paths) + bg_neg, list(train_labels) + [1] * len(bg_neg)
train_masks = [mask_of(p) if y == 0 else "" for p, y in zip(train_paths, train_labels)]
backgrounds = sorted(str(p) for p in (rw_dir / "backgrounds" / "train").glob("*.jpg"))
counts = np.bincount(train_labels, minlength=len(NAMES))
class_weights = len(train_labels) / (len(NAMES) * counts)
class_weights[1:] *= args.neg_weight
print(f"Start: {base_run.name} -> {run_dir}; train {dict(zip(NAMES, counts.tolist()))}, "
      f"{sum(1 for m in train_masks if m)} supported leaves with a mask, {len(backgrounds)} backgrounds")
print(f"Validation: {check['valid']} + {len(phone_valid)} phone-style; threshold {THR}", flush=True)

SIZE = ac.IMAGE_SIZE
plain_aug = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.25, fill_mode="reflect"),
    tf.keras.layers.RandomZoom(height_factor=(-0.25, 0.3), fill_mode="reflect"),
    tf.keras.layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
])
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
    u = lambda lo, hi: tf.random.uniform([], lo, hi)  # noqa: E731
    p = lambda: tf.random.uniform([])  # noqa: E731
    x = x * u(0.6, 1.35)
    x = 255.0 * tf.pow(tf.clip_by_value(x, 0, 255) / 255.0, u(0.75, 1.35))
    warm = u(-0.15, 0.15)
    x = x * tf.stack([1 + warm, 1.0, 1 - warm]) * tf.random.uniform([3], 0.95, 1.05)
    grey = tf.reduce_mean(x, -1, keepdims=True)
    x = grey + (x - grey) * u(0.65, 1.35)
    x = tf.image.adjust_contrast(x, u(0.7, 1.3))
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
    has_mask = tf.logical_and(tf.equal(label, 0), tf.strings.length(mask_path) > 0)

    def with_new_background():
        m = tf.io.decode_png(tf.io.read_file(mask_path), channels=1)
        m = tf.image.resize(tf.cast(m, tf.float32), SIZE)
        both = leaf_aug(tf.concat([img, m], -1)[None], training=True)[0]
        leaf_px, m2 = both[..., :3], both[..., 3:] / 255.0
        m2 = tf.nn.avg_pool2d(m2[None], 3, 1, "SAME")[0]
        return leaf_px * m2 + load_background() * (1 - m2)

    x = tf.cond(tf.logical_and(has_mask, tf.random.uniform([]) < args.composite), with_new_background,
                lambda: plain_aug(img[None], training=True)[0])
    x = tf.clip_by_value(x, 0, 255)
    x.set_shape((*SIZE, 3))
    x = tf.cond(tf.random.uniform([]) < 1.0 - args.clean_share, lambda: photometric(x), lambda: x)
    return x, label


w_const = tf.constant(class_weights, tf.float32)
train_ds = (tf.data.Dataset.from_tensor_slices((train_paths, train_masks, np.asarray(train_labels, np.int32)))
            .shuffle(len(train_paths), seed=SEED, reshuffle_each_iteration=True).repeat()
            .map(train_example, num_parallel_calls=AUTOTUNE).batch(args.batch)
            .map(lambda x, y: (ac.scale_pixels(x), tf.one_hot(y, len(NAMES)), tf.gather(w_const, y)),
                 num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE))


def eval_ds(paths):
    ds = tf.data.Dataset.from_tensor_slices(list(paths))
    return ds.map(lambda p: ac.scale_pixels(ac.tf_load_image(p)), num_parallel_calls=AUTOTUNE).batch(64).prefetch(AUTOTUNE)


valid_paths, valid_labels = files["valid"]
valid_labels = np.asarray(valid_labels)
valid_x, phone_x = eval_ds(valid_paths), eval_ds(phone_valid)


def p_not(m, ds):
    return 1.0 - m.predict(ds, verbose=0)[:, 0]


def score(m, thr=None):
    """Scores at `thr`; with thr=None, picks the threshold (0.50..0.98) that keeps clean false reject and
    false accept inside the limits with the fewest phone-style photos turned away (THR if none fits)."""
    pv, pp = p_not(m, valid_x), p_not(m, phone_x)
    sup = valid_labels == 0
    at = lambda t: (float(np.mean(pv[sup] >= t)), float(np.mean(pv[~sup] < t)), float(np.mean(pp >= t)), t)  # noqa: E731
    if thr is not None:
        return at(thr)
    fits = [s for s in (at(round(t, 2)) for t in np.arange(args.thr_min, 0.985, 0.01)) if s[0] <= max_fr and s[1] <= max_fa]
    return min(fits, key=lambda s: (s[2], s[1])) if fits else at(THR)


model = model_io.load_keras(base_run / "gate_classifier.keras")
base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
base.trainable = True
for layer in base.layers[:-args.unfreeze]:
    layer.trainable = False
for layer in base.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(args.lr), loss="categorical_crossentropy",
              metrics=[tf.keras.metrics.CategoricalAccuracy(name="accuracy")])

best_w, last_w, state_file = run_dir / "best.weights.h5", run_dir / "last.weights.h5", run_dir / "resume_state.json"
if args.resume and state_file.exists():
    st = json.loads(state_file.read_text())
    base_clean_fr, base_fa, base_phone_fr = st["base"]
    model.load_weights(last_w)
    start_epoch, best_score = st["epoch"], st["best_score"]
    best_thr = st.get("best_thr", THR)
    print(f"Resuming after epoch {start_epoch} (best phone-style false reject {-best_score:.4f})")
else:
    print("Scoring the current gate...", flush=True)
    base_clean_fr, base_fa, base_phone_fr, _ = score(model, THR)
    model.save_weights(best_w)
    start_epoch, best_score, best_thr = 0, -base_phone_fr, THR
    print(f"Base gate: clean valid false reject {base_clean_fr:.4f}, false accept {base_fa:.4f}, "
          f"phone-style valid false reject {base_phone_fr:.4f}", flush=True)
max_fr, max_fa = base_clean_fr + args.max_extra, base_fa + args.max_extra
print(f"Epochs are kept only with clean false reject <= {max_fr:.4f} and false accept <= {max_fa:.4f}", flush=True)


class Keeper(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.wait = 0

    def on_epoch_end(self, epoch, logs=None):
        global best_score, best_thr
        fr, fa, pfr, thr = score(self.model)
        ok = fr <= max_fr and fa <= max_fa
        print(f"  epoch {epoch + 1}: threshold {thr:.2f}: clean false reject {fr:.4f}, false accept {fa:.4f}, "
              f"phone-style false reject {pfr:.4f}{'' if ok else '  (outside the limits)'}", flush=True)
        self.model.save_weights(last_w)
        if ok and -pfr > best_score:
            best_score, best_thr, self.wait = -pfr, thr, 0
            self.model.save_weights(best_w)
            print(f"  new best: phone-style false reject {pfr:.4f} at threshold {thr:.2f}", flush=True)
        else:
            self.wait += 1
            if self.wait % 2 == 0:
                lr = max(float(self.model.optimizer.learning_rate.numpy()) * 0.3, 1e-7)
                self.model.optimizer.learning_rate.assign(lr)
                print(f"  learning rate -> {lr:.1e}")
        state_file.write_text(json.dumps({"epoch": epoch + 1, "best_score": best_score, "best_thr": best_thr,
                                          "base": [base_clean_fr, base_fa, base_phone_fr]}))
        if self.wait >= args.patience:
            print("No improvement for a while: stopping.")
            self.model.stop_training = True


t0 = time.time()
epochs, steps = (2, 3) if args.quick else (args.epochs, args.steps)
if start_epoch < epochs:
    model.fit(train_ds, epochs=epochs, initial_epoch=start_epoch, steps_per_epoch=steps, verbose=2,
              callbacks=[Keeper(), tf.keras.callbacks.CSVLogger(run_dir / "training_log.csv", append=True)])
minutes = (time.time() - t0) / 60

model.load_weights(best_w)
model.save(run_dir / "gate_classifier.keras")
ac.write_json(run_dir / "gate_names.json", NAMES)
sample = next(iter(valid_x))[:4].numpy()
model_io.export_tflite(model, run_dir / "gate_classifier.tflite", check_images=sample)

# ---- test, old vs new, with the backend's image code on the exported .tflite files
heldout = [str(p) for p in sorted(Path("~/UrbanAgriCare_local/other_leaves_heldout").expanduser().rglob("*")) if ac.is_image(p)]


def tflite_p_not(path, paths):
    pred = model_io.Predictor(path)
    out = []
    for i in range(0, len(paths), 32):
        out.append(pred(np.stack([ac.scale_pixels(ac.load_image_pil(p)) for p in paths[i:i + 32]])))
    return 1.0 - np.concatenate(out)[:, 0] if out else np.zeros(0)


test_paths, test_labels = files["test"]
test_labels = np.asarray(test_labels)
result = {}
for name, path, T in (("old", base_run / "gate_classifier.tflite", THR), ("new", run_dir / "gate_classifier.tflite", best_thr)):
    pt = tflite_p_not(path, test_paths)
    sup = test_labels == 0
    result[name] = {
        "clean_test_false_reject": float(np.mean(pt[sup] >= T)),
        "test_false_accept": float(np.mean(pt[~sup] < T)),
        "test_false_accept_not_leaf": float(np.mean(pt[test_labels == 1] < T)),
        "test_false_accept_other_plant": float(np.mean(pt[test_labels == 2] < T)) if (test_labels == 2).any() else None,
        "phone_style_test_false_reject": float(np.mean(tflite_p_not(path, phone_test) >= T)),
        "other_leaves_heldout_false_accept": float(np.mean(tflite_p_not(path, heldout) < T)) if heldout else None,
    }
o, n = result["old"], result["new"]
passes = (n["clean_test_false_reject"] <= o["clean_test_false_reject"] + args.max_extra
          and n["test_false_accept"] <= o["test_false_accept"] + args.max_extra
          and (o["other_leaves_heldout_false_accept"] is None
               or n["other_leaves_heldout_false_accept"] <= o["other_leaves_heldout_false_accept"] + args.max_extra)
          and n["phone_style_test_false_reject"] < o["phone_style_test_false_reject"])
lines = [f"Gate fine-tuned for phone photos: {run_dir}", f"Threshold on P(not a supported leaf): old gate {THR}, new gate {best_thr} (picked on validation photos)", "",
         f"{'':40s}{'old gate':>12s}{'new gate':>12s}"]
for k in o:
    if o[k] is not None:
        lines.append(f"{k:40s}{o[k]:12.2%}{n[k]:12.2%}")
lines += ["", f"Do-no-harm rule (clean false reject, false accept and held-out other plants let through at most +{args.max_extra:.1%}, phone-style false "
          f"reject lower): {'PASSES' if passes else 'FAILS'}"]
report = "\n".join(lines)
print("\n" + report)
(run_dir / "test_report.txt").write_text(report + "\n")
meta = dict(base_meta)
meta.update({"threshold_not_supported": best_thr, "threshold_old_gate": THR, "started_from": str(base_run), "training_minutes": round(minutes, 1), "created": datetime.now().isoformat(timespec="seconds"),
             "test": {"accuracy": None, "false_accept": n["test_false_accept"], "false_reject": n["clean_test_false_reject"]},
             "realworld": result, "passes_do_no_harm": passes, "args_realworld": vars(args)})
ac.write_json(run_dir / "metadata.json", meta)
print(f"DONE in {minutes:.0f} min: {run_dir}")
