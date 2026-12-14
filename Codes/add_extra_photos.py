"""Make a new Datasets version = an existing one + new photos, without re-splitting anything.

    python Codes/add_extra_photos.py --base ~/UrbanAgriCare_local/Datasets \\
        --out ~/UrbanAgriCare_local/Datasets_v3 --extra "raw_data/DATASET/extra" \\
        --only "Bacterial Leaf Blight" --only "Brown Spot" ... --dedup-against "<raw rice folder>"

Every photo already in --base keeps its split, so a model trained on --base can be
compared fairly on the new test set. The new photos (extra/<class>/*):
  * are checked by content against each other and every photo under --dedup-against
  * are each their own group, split 70/15/15 per class with a fixed seed
  * are shrunk to --max-side like prepare_datasets.py does
--base is copied with APFS clones (no extra disk space) and is never changed.
"""
import argparse
import csv
import hashlib
import random
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import agri_common as ac

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--extra", required=True, help="folder with one sub-folder per class")
ap.add_argument("--only", action="append", default=[], help="only these classes (repeatable)")
ap.add_argument("--dedup-against", action="append", default=[], help="folders of photos already used")
ap.add_argument("--max-side", type=int, default=384)
ap.add_argument("--valid", type=float, default=0.15)
ap.add_argument("--test", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--near-corr", type=float, default=0.97,
                help="photos whose 24x24 colour thumbnails correlate at least this much are the same photo")
ap.add_argument("--max-per-class", type=int, default=0, help="at most this many new photos per class (0 = all)")
ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()

base, out = Path(args.base).expanduser(), Path(args.out).expanduser()
extra = Path(args.extra).expanduser()
if out.exists():
    sys.exit(f"{out} already exists; pick another --out. Nothing was changed.")
dropped = ac.read_dropped(base)


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


seen = set()
for d in args.dedup_against:
    for p in Path(d).expanduser().rglob("*"):
        if ac.is_image(p):
            seen.add(md5(p))
print(f"{len(seen)} known photos to check against")

def thumbs(paths) -> np.ndarray:
    """24x24 colour thumbnails, mean-removed and scaled to length 1 (so a dot product is a correlation)."""
    from PIL import Image, ImageOps
    out = []
    for p in paths:
        with Image.open(p) as im:
            t = ImageOps.exif_transpose(im).convert("RGB").resize((24, 24), Image.BILINEAR)
        v = np.asarray(t, dtype=np.float32).ravel()
        v -= v.mean()
        out.append(v / (np.linalg.norm(v) + 1e-6))
    return np.stack(out) if out else np.zeros((0, 24 * 24 * 3), np.float32)


plan, summary = [], []
for cdir in sorted(p for p in extra.iterdir() if p.is_dir()):
    c = cdir.name
    if args.only and c not in args.only:
        continue
    if c not in ac.DISEASE_NAMES or c in dropped:
        sys.exit(f"'{c}' is not one of the model's classes")
    keep, dupes = [], 0
    for p in sorted(cdir.rglob("*")):
        if not ac.is_image(p):
            continue
        h = md5(p)
        if h in seen:
            dupes += 1
            continue
        seen.add(h)
        keep.append(p)
    # near-duplicates: the same leaf photo resized, re-saved, slightly rotated/zoomed or re-lit
    # (thumbnail correlation >= --near-corr). They are grouped and kept in one split.
    t_new = thumbs(keep)
    t_old = thumbs([p for p in base.glob(f"*/*/{c}/*") if ac.is_image(p)])
    near_old = np.zeros(len(keep), bool)
    parent = list(range(len(keep)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(0, len(keep), 500):
        if len(t_old):
            near_old[i:i + 500] = (t_new[i:i + 500] @ t_old.T >= args.near_corr).any(1)
        sim = t_new[i:i + 500] @ t_new.T
        for a_, b_ in zip(*np.nonzero(sim >= args.near_corr)):
            ra, rb = find(i + a_), find(b_)
            if ra != rb:
                parent[ra] = rb
    groups = {}
    for i, p in enumerate(keep):
        groups.setdefault(find(i), []).append(i)
    # a group touching a photo already in the base version is left out (it is already there)
    groups = [g for g in groups.values() if not near_old[g].any()]
    n_old = int(near_old.sum())
    rng = random.Random(f"{args.seed}:{c}")
    groups.sort(key=lambda g: keep[g[0]].name)
    rng.shuffle(groups)
    if args.max_per_class:
        cut, tot = [], 0
        for g in groups:
            if tot >= args.max_per_class:
                break
            cut.append(g)
            tot += len(g)
        groups = cut
    n = sum(len(g) for g in groups)
    n_te, n_va = round(n * args.test), round(n * args.valid)
    done = {"test": 0, "valid": 0, "train": 0}
    for g in groups:
        split = "test" if done["test"] < n_te else "valid" if done["valid"] < n_va else "train"
        for i in g:
            plan.append((c, split, keep[i]))
        done[split] += len(g)
    n_groups_multi = sum(1 for g in groups if len(g) > 1)
    summary.append((c, n, done["train"], done["valid"], done["test"], dupes, n_old, n_groups_multi))

print(f"{'class':28s} {'new':>6s} {'train':>6s} {'valid':>6s} {'test':>5s} {'exact dupes':>11s} "
      f"{'near old':>8s} {'near-dup groups':>15s}")
for row in summary:
    print(f"{row[0]:28s} {row[1]:6d} {row[2]:6d} {row[3]:6d} {row[4]:5d} {row[5]:11d} {row[6]:8d} {row[7]:15d}")
if args.dry_run or not plan:
    sys.exit(0 if args.dry_run else "Nothing to add.")

print(f"Cloning {base} -> {out}")
subprocess.run(["cp", "-cR", str(base), str(out)], check=True)
ds_of = {"Chilli": "Chilli_Cleaned", "Rice": "Rice_Cleaned_Complete"}
from PIL import Image, ImageOps  # noqa: E402

rows = []
for c, split, p in plan:
    ds = ds_of.get(ac.crop_of_class(c), "PlantVillage_Cleaned")
    dst = out / ds / split / c / (p.stem + ".jpg")
    k = 1
    while dst.exists():
        dst = dst.with_name(f"{p.stem}_{k}.jpg")
        k += 1
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if args.max_side and max(im.size) > args.max_side:
                im.thumbnail((args.max_side, args.max_side), Image.LANCZOS)
            im.save(dst, "JPEG", quality=95)
    except Exception as e:
        print(f"  skipped unreadable {p} ({e})")
        continue
    rows.append([ds, c, split, f"extra:{p.name}", str(p), str(dst.relative_to(out)),
                 "Mendeley Data zfwkkdj6dk v2 (rice leaf diseases)" if p.name.startswith("mdl_zfwkkdj6dk_")
                 else "extra photos", "CC BY 4.0" if p.name.startswith("mdl_") else "not recorded"])
with open(out / "split_manifest.csv", "a", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows(rows)
for f in ("bad_images.txt",):  # re-checked by check_dataset.py on the new folder
    if (out / f).exists():
        (out / f).rename(out / f"{f}.from_base")
cnt = Counter((r[1], r[2]) for r in rows)
note = ["", f"## Added on top of {base.name} (add_extra_photos.py)", "",
        "Every photo of the base version kept its split. New photos: exact and near-duplicates (thumbnail "
        f"correlation >= {args.near_corr}) grouped and kept in one split; near-copies of base photos left out; split "
        f"{1 - args.valid - args.test:.0%}/{args.valid:.0%}/{args.test:.0%} per class:", "",
        "| Class | Train | Valid | Test |", "|---|---:|---:|---:|"]
note += [f"| {c} | {cnt[(c, 'train')]} | {cnt[(c, 'valid')]} | {cnt[(c, 'test')]} |" for c, *_ in summary]
with open(out / "README.md", "a", encoding="utf-8") as f:
    f.write("\n".join(note) + "\n")
print(f"Added {len(rows)} photos. Next: python Codes/check_dataset.py --data {out} --full")
