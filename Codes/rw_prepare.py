"""Prepare the real-world robustness data (fast; uses all CPU cores).

    python Codes/rw_prepare.py --data ~/UrbanAgriCare_local/Datasets_v3 --out ~/UrbanAgriCare_local/realworld \
        --negatives ~/UrbanAgriCare_local/negatives

Writes into --out:
  masks/<rel path>.png         leaf masks for a sample of training photos (plain-background ones only)
  masks_index.json             rel path -> mask file, for train_realworld.py
  backgrounds/train|test/      busy backgrounds (object photos + made-up soil/table/skin textures),
                               split so test backgrounds are never seen in training
  phone_style/valid|test/<class>/   phone-style copies of validation / test photos (one per photo,
                               up to --per-class per class): new background, light, blur, JPEG
Nothing in --data is changed.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agri_common as ac  # noqa: E402
import realworld as rw  # noqa: E402
from PIL import Image  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--negatives", default=None, help="folder of non-leaf photos to use as backgrounds")
ap.add_argument("--train-per-class", type=int, default=400, help="training photos per class to make masks for")
ap.add_argument("--per-class", type=int, default=80, help="phone-style photos per class for valid and test")
ap.add_argument("--max-backgrounds", type=int, default=3000)
ap.add_argument("--workers", type=int, default=0)
a = ap.parse_args()

data, out = Path(a.data).expanduser(), Path(a.out).expanduser()
out.mkdir(parents=True, exist_ok=True)


def make_mask(args):
    path, rel = args
    try:
        with Image.open(path) as im:
            m = rw.leaf_mask_for_compositing(im)
    except Exception:
        return rel, None
    if m is None:
        return rel, None
    dst = out / "masks" / (rel + ".png")
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(m).save(dst)
    return rel, str(dst)


def make_background(args):
    src, dst, seed = args
    try:
        if src is None:
            img = rw.procedural_background(random.Random(seed))
        else:
            with Image.open(src) as im:
                im = im.convert("RGB")
                im.thumbnail((320, 320))
                img = im
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        img.save(dst, "JPEG", quality=90)
        return dst
    except Exception:
        return None


def make_phone(args):
    path, rel, cls, split, bgs = args
    rng = random.Random(rw.stable_hash(rel))
    try:
        with Image.open(path) as im:
            im.load()
            m = rw.leaf_mask_for_compositing(im)
            img = rw.phone_style(im, m, [Path(b) for b in bgs], rng)
    except Exception as e:
        return f"skip {rel}: {e}"
    dst = out / "phone_style" / split / cls / (Path(rel).stem + ".jpg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst, "JPEG", quality=92)
    return None


if __name__ == "__main__":
    t0 = time.time()
    workers = a.workers or None
    with ProcessPoolExecutor(workers) as pool:
        # 1. Backgrounds.
        srcs = []
        if a.negatives:
            neg = Path(a.negatives).expanduser()
            srcs = sorted(p for p in neg.rglob("*") if ac.is_image(p) and "Faces" not in str(p))
            random.Random(0).shuffle(srcs)
            srcs = srcs[: a.max_backgrounds]
        jobs = []
        for p in srcs:
            split = "test" if rw.stable_hash(str(p)) % 5 == 0 else "train"
            jobs.append((str(p), str(out / "backgrounds" / split / f"obj_{rw.stable_hash(str(p)):08x}.jpg"), 0))
        for i in range(600):
            split = "test" if i % 5 == 0 else "train"
            jobs.append((None, str(out / "backgrounds" / split / f"tex_{i:04d}.jpg"), 1000 + i))
        bgs = [d for d in pool.map(make_background, jobs, chunksize=32) if d]
        bg_train = sorted(b for b in bgs if "/train/" in b)
        bg_test = sorted(b for b in bgs if "/test/" in b)
        print(f"backgrounds: {len(bg_train)} train, {len(bg_test)} test ({time.time() - t0:.0f}s)", flush=True)

        # 2. Masks for a sample of training photos.
        train = ac.limit_split(ac.list_split(data, "train", "disease"), a.train_per_class, seed=1)
        jobs = [(p, str(Path(p).relative_to(data))) for p in train.paths]
        index = {rel: m for rel, m in pool.map(make_mask, jobs, chunksize=16) if m}
        ac.write_json(out / "masks_index.json", index)
        print(f"masks: {len(index)} of {len(jobs)} sampled training photos are plain-background leaves "
              f"({time.time() - t0:.0f}s)", flush=True)

        # 3. Phone-style valid (train backgrounds) and test (test backgrounds) sets.
        for split, pool_bgs in (("valid", bg_train), ("test", bg_test)):
            s = ac.limit_split(ac.list_split(data, split, "disease"), a.per_class, seed=2)
            jobs = [(p, str(Path(p).relative_to(data)), c, split, pool_bgs)
                    for p, c in zip(s.paths, s.disease)]
            errs = [e for e in pool.map(make_phone, jobs, chunksize=8) if e]
            print(f"phone_style/{split}: {len(jobs) - len(errs)} photos ({time.time() - t0:.0f}s)", flush=True)
            for e in errs[:5]:
                print("  ", e)
    print("READY")
