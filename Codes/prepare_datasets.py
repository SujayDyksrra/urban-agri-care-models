"""Build Datasets/ (train/valid/test) from the raw downloaded datasets, without leaks.

    python Codes/prepare_datasets.py --raw "raw_data/DATASET"

The raw folder holds the datasets as downloaded:
    Chilli Plant Diseases Dataset/{train,valid,test}/<class>/   (already split, but leaky)
    Rice_Leaf_AUG/<class>/                                      (no split; many aug_* copies)
    archive/PlantVillage/<class>/                               (no split; a nested duplicate
                                                                 archive/PlantVillage/PlantVillage/ is ignored)
    extra/<class>/                                              (optional: more real photos, e.g.
                                                                 from Mendeley, named with the 29 class names)
Each of the first three can sit anywhere inside --raw; the script finds them by
name. extra/ must sit directly in --raw; it is skipped while missing or empty.

Why not reuse the old splits: almost every chilli valid/test photo is also in
train as a rotated or flipped copy (ROTATE90-..., FLIPV-...), and the rice aug_*
photos are copies of the originals. A model can then score highly on test just
by remembering photos, which says nothing about real photos. This script:
  * removes byte-identical duplicates (and the nested PlantVillage copy)
  * groups each photo with its rotated/flipped copies (by file name) and puts
    the whole group in ONE split, so no photo leaks between train/valid/test
  * keeps only the original of each group in valid/test (copies stay in train)
  * leaves rice aug_* copies out by default, because their originals can't be
    traced; train.py's own augmentation replaces them (--rice-aug train keeps
    them in train only)
  * splits each class 70/15/15 (change with --valid/--test), with a fixed seed
  * adds the photos in extra/<class>/ as originals: rice classes to
    Rice_Cleaned_Complete, Chilli* to Chilli_Cleaned, the rest to
    PlantVillage_Cleaned; each is checked by content against every other photo,
    is its own group, and the extras of each class are split 70/15/15 too
  * leaves out classes given with --drop (and lists them in
    Datasets/dropped_classes.txt, so training and evaluation skip them)
  * saves each photo as a quality-95 JPEG no bigger than --max-side pixels
    (default 384; 0 keeps the files as they are), which saves a lot of disk
    space and loses nothing, as the model looks at 224x224 pixels
It only COPIES photos into Datasets/; the raw folder is only read. It refuses to
overwrite an existing Datasets/<name> folder (rename the old one first, or use --out).
It writes Datasets/split_manifest.csv (source -> destination) and a summary.
"""
import argparse
import csv
import errno
import hashlib
import json
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import agri_common as ac

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--raw", required=True, help="folder that contains the downloaded datasets")
ap.add_argument("--out", default=str(ac.DEFAULT_DATA_DIR), help="where to build the datasets (default: Datasets/)")
ap.add_argument("--valid", type=float, default=0.15)
ap.add_argument("--test", type=float, default=0.15)
ap.add_argument("--rice-aug", choices=["exclude", "train"], default="exclude",
                help="what to do with rice aug_* copies (default: leave them out)")
ap.add_argument("--drop", action="append", default=[], metavar="CLASS",
                help="leave this class out (repeat for several), e.g. --drop \"Chilli__Damping_Off\"")
ap.add_argument("--max-side", type=int, default=384,
                help="shrink photos so their longest side is at most this (0 = copy unchanged)")
ap.add_argument("--sources", default=str(Path(__file__).with_name("dataset_sources.json")),
                help="json describing where the photos come from (for the README and manifest)")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--dry-run", action="store_true", help="only print what would be copied")
args = ap.parse_args()

raw = Path(args.raw).expanduser().resolve()
out = Path(args.out).expanduser().resolve()
if not raw.is_dir():
    sys.exit(f"Raw dataset folder not found: {raw}")
dropped = set(args.drop)
if dropped - set(ac.DISEASE_NAMES):
    sys.exit(f"--drop names that aren't among the 29 classes: {sorted(dropped - set(ac.DISEASE_NAMES))}")

SOURCES = {  # output folder -> raw folder name
    "Chilli_Cleaned": "Chilli Plant Diseases Dataset",
    "Rice_Cleaned_Complete": "Rice_Leaf_AUG",
    "PlantVillage_Cleaned": "PlantVillage",
}


def find(name):
    hits = sorted((p for p in [raw, *raw.rglob(name)] if p.is_dir() and p.name == name),
                  key=lambda p: len(p.parts))
    if not hits:
        sys.exit(f"Can't find a folder named '{name}' inside {raw}")
    return hits[0]  # the shallowest: skips archive/PlantVillage/PlantVillage


AUG_PREFIX = re.compile(r"^((rotate|rot|flip|flipv|fliph|mirror)[-_ ]?\d*[-_ ]?)+", re.I)
AUG_SUFFIX = re.compile(r"([-_ ](rotate|rot|flip|flipv|fliph|mirror)[-_ ]?\d*)+$", re.I)


def group_key(path: Path) -> str:
    """Name with augmentation tags removed: 'ROTATE90-leaf1.jpg' and 'FLIPV-leaf1.jpg' -> 'leaf1'."""
    stem = AUG_PREFIX.sub("", path.stem)
    stem = AUG_SUFFIX.sub("", stem)
    return stem.lower() or path.stem.lower()


def is_aug_copy(path: Path) -> bool:
    return group_key(path) != path.stem.lower()


cloud_only = []


def read(path: Path) -> bytes | None:
    for attempt in range(3):
        try:
            return path.read_bytes()
        except OSError as e:
            if e.errno in (errno.EDEADLK, errno.EAGAIN, 35, 11):  # iCloud file not downloaded yet
                time.sleep(0.5 * (attempt + 1))
                continue
            raise
    cloud_only.append(path)
    return None


SOURCES_INFO = json.loads(Path(args.sources).read_text(encoding="utf-8")) if Path(args.sources).exists() else {}
UNKNOWN_SOURCE = {"name": "source not recorded", "license": "not recorded", "url": ""}


def source_of(path: Path) -> dict:
    """Where a raw photo comes from: by file-name prefix, else by its path inside --raw (longest key wins)."""
    for prefix in sorted(SOURCES_INFO.get("by_file_prefix", {}), key=len, reverse=True):
        if path.name.startswith(prefix):
            return SOURCES_INFO["by_file_prefix"][prefix]
    try:
        rel = path.relative_to(raw).as_posix()
    except ValueError:
        rel = path.as_posix()
    for key in sorted(SOURCES_INFO.get("by_path", {}), key=len, reverse=True):
        if rel == key or rel.startswith(key.rstrip("/") + "/") or f"/{key.rstrip('/')}/" in f"/{rel}":
            return SOURCES_INFO["by_path"][key]
    return UNKNOWN_SOURCE


def dataset_of_class(cname: str) -> str:
    crop = ac.crop_of_class(cname)
    return {"Chilli": "Chilli_Cleaned", "Rice": "Rice_Cleaned_Complete"}.get(crop, "PlantVillage_Cleaned")


def split_keys(keys: list) -> dict:
    """70/15/15 (by --valid/--test) over shuffled group keys; tiny classes go all to train."""
    keys = sorted(keys)
    rng.shuffle(keys)
    n = len(keys)
    n_test = max(1, round(n * args.test)) if n >= 3 else 0
    n_valid = max(1, round(n * args.valid)) if n >= 3 else 0
    return {k: ("test" if i < n_test else "valid" if i < n_test + n_valid else "train")
            for i, k in enumerate(keys)}


def images_in(class_dir: Path):
    for p in sorted(class_dir.rglob("*")):
        if ac.is_image(p) and p.stat().st_size > 0:
            yield p


# 1. Collect photos per output dataset and class
plan = []  # (dataset, class, split, source, dest_name, group)
summary = []
rng = random.Random(args.seed)
all_hashes = {}  # md5 of every photo kept so far -> path (to deduplicate the extra photos)
for ds, raw_name in SOURCES.items():
    root = find(raw_name)
    print(f"{ds}: reading {root}")
    if ds == "Chilli_Cleaned":
        class_dirs = defaultdict(list)
        for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for c in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                class_dirs[c.name].append(c)
    else:
        class_dirs = {c.name: [c] for c in sorted(root.iterdir())
                      if c.is_dir() and c.name != root.name and not c.name.startswith(".")}

    for cname, dirs in sorted(class_dirs.items()):
        if cname not in ac.DISEASE_NAMES:
            sys.exit(f"Unknown class folder '{cname}' in {raw_name}. Rename it to one of the "
                     "29 names in models/class_names.json.")
        if cname in dropped:
            print(f"  leaving out {cname} (--drop)")
            continue
        seen_hash = {}
        groups = defaultdict(list)
        skipped_aug = dupes = 0
        for d in dirs:
            for p in images_in(d):
                if ds == "Rice_Cleaned_Complete" and p.name.lower().startswith("aug"):
                    if args.rice_aug == "exclude":
                        skipped_aug += 1
                        continue
                    groups["__aug__"].append(p)
                    continue
                data = read(p)
                if data is None:
                    continue
                h = hashlib.md5(data).hexdigest()
                if h in seen_hash:
                    dupes += 1
                    continue
                seen_hash[h] = p
                all_hashes.setdefault(h, p)
                groups[group_key(p)].append(p)

        aug_only = groups.pop("__aug__", [])
        keys = sorted(groups)
        n = len(keys)
        split_of = split_keys(keys)
        counts = Counter()
        for k in keys:
            split = split_of[k]
            members = sorted(groups[k], key=lambda p: (is_aug_copy(p), p.name))
            if split != "train":
                members = members[:1]  # only the original photo in valid/test
            for p in members:
                plan.append((ds, cname, split, p, k))
                counts[split] += 1
        for p in aug_only:
            plan.append((ds, cname, "train", p, "__aug__"))
            counts["train"] += 1
        summary.append((ds, cname, n, counts["train"], counts["valid"], counts["test"], dupes, skipped_aug))

# 2. Extra photos: raw/extra/<class>/, each one an original of its own
extra_root = raw / "extra"
extra_dirs = sorted(d for d in extra_root.iterdir() if d.is_dir() and not d.name.startswith(".")) \
    if extra_root.is_dir() else []
if extra_dirs:
    print(f"Extra photos: reading {extra_root}")
for d in extra_dirs:
    cname = d.name
    if cname not in ac.DISEASE_NAMES:
        sys.exit(f"Unknown class folder '{cname}' in {extra_root}. Rename it to one of the "
                 "29 names in models/class_names.json.")
    if cname in dropped:
        print(f"  leaving out extra/{cname} (--drop)")
        continue
    ds = dataset_of_class(cname)
    keys, dupes = {}, 0
    for p in images_in(d):
        data = read(p)
        if data is None:
            continue
        h = hashlib.md5(data).hexdigest()
        if h in all_hashes:
            dupes += 1
            continue
        all_hashes[h] = p
        keys[f"extra:{p.relative_to(d)}"] = p
    split_of = split_keys(list(keys))
    counts = Counter()
    for k, p in sorted(keys.items()):
        plan.append((ds, cname, split_of[k], p, k))
        counts[split_of[k]] += 1
    summary.append((ds, f"{cname} (extra)", len(keys), counts["train"], counts["valid"], counts["test"], dupes, 0))

if cloud_only:
    sys.exit(f"\n{len(cloud_only)} photos are stored in iCloud only and couldn't be read, e.g.\n  {cloud_only[0]}\n"
             "In Finder, right-click the dataset folder and choose 'Download Now', wait until the cloud "
             "icons disappear, then run this again.")

print(f"\n{'dataset/class':58s} {'groups':>6s} {'train':>6s} {'valid':>6s} {'test':>5s} {'dupes':>6s} {'aug out':>7s}")
for ds, c, n, tr, va, te, du, sa in summary:
    print(f"{ds + '/' + c:58s} {n:6d} {tr:6d} {va:6d} {te:5d} {du:6d} {sa:7d}")
tot = Counter(s for _, _, s, _, _ in plan)
print(f"{'TOTAL':58s} {'':6s} {tot['train']:6d} {tot['valid']:6d} {tot['test']:5d}")
per_class = Counter()
for _, c, n, *_ in summary:
    per_class[c.replace(" (extra)", "")] += n
small = [(c, n) for c, n in sorted(per_class.items()) if n < 50]
if small:
    print("\nClasses with fewer than 50 distinct photos (expect weaker, noisier results): "
          + ", ".join(f"{c} ({n})" for c, n in small))

if dropped:
    print(f"\nLeft out (--drop): {', '.join(sorted(dropped))}")
if args.dry_run:
    print("\nDry run: nothing copied.")
    sys.exit(0)

existing = [out / ds for ds in SOURCES if (out / ds).exists()]
if existing:
    sys.exit(f"\nAlready exists: {', '.join(map(str, existing))}\nRename it (e.g. to "
             f"{existing[0].name}_old) or pass --out <new folder>, then run again. Nothing was copied.")

# 3. Copy (shrunk to --max-side)
def copy_photo(src: Path, dst: Path) -> Path:
    """Copy src to dst, or save it as a quality-95 JPEG with its longest side <= --max-side."""
    if args.max_side:
        try:
            from PIL import Image, ImageOps
            with Image.open(src) as im:
                if max(im.size) > args.max_side:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((args.max_side, args.max_side), Image.LANCZOS)
                    dst = dst.with_suffix(".jpg")
                    im.save(dst, "JPEG", quality=95)
                    return dst
        except Exception as e:  # unreadable here: copy as is, check_dataset.py will flag it
            print(f"  couldn't shrink {src} ({e}); copying it unchanged")
    shutil.copy2(src, dst)
    return dst


manifest = out / "split_manifest.csv"
out.mkdir(parents=True, exist_ok=True)
used = set()
copied = []  # (dataset, class, split, source name) of every photo copied
with open(manifest, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "class", "split", "group", "source", "destination", "source_dataset", "license"])
    for i, (ds, cname, split, src, key) in enumerate(plan, 1):
        dst = out / ds / split / cname / src.name
        n = 1
        # compare without the extension, since shrunk photos become .jpg
        while dst.with_suffix("") in used:
            dst = dst.with_name(f"{src.stem}_{n}{src.suffix}")
            n += 1
        used.add(dst.with_suffix(""))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst = copy_photo(src, dst)
        info = source_of(src)
        w.writerow([ds, cname, split, key, str(src), str(dst.relative_to(out)), info["name"], info["license"]])
        copied.append((ds, cname, split, info["name"]))
        if i % 2000 == 0:
            print(f"  copied {i}/{len(plan)}")
dropped_file = out / ac.DROPPED_FILE_NAME
if dropped:
    dropped_file.write_text("# Classes left out by prepare_datasets.py --drop; training and evaluation skip them.\n"
                            + "".join(f"{c}\n" for c in sorted(dropped)), encoding="utf-8")
    print(f"Wrote {dropped_file}: {len(dropped)} classes left out")
elif dropped_file.exists():
    print(f"Note: {dropped_file} already exists and lists classes to leave out; edit it if that's wrong.")


def write_readme():
    """Datasets/README.md: layout, classes and counts, how the splits were made, sources and licenses."""
    counts = Counter((ds, c, sp) for ds, c, sp, _ in copied)
    by_source = Counter(name for *_, name in copied)
    src_info = {}
    for group in ("by_file_prefix", "by_path"):
        for v in SOURCES_INFO.get(group, {}).values():
            src_info.setdefault(v["name"], v)
    src_info.setdefault(UNKNOWN_SOURCE["name"], UNKNOWN_SOURCE)
    extra_by_class = Counter(c for ds, c, sp, src, k in plan if k.startswith("extra:"))
    L = ["# Urban Agri-Care leaf photo datasets", "",
         f"Built by `Codes/prepare_datasets.py` on {time.strftime('%Y-%m-%d %H:%M')} from `{raw}`.",
         "The raw folder was only read; every photo here is a copy.", "",
         "## Layout", "", "```", "Datasets/"]
    for ds in SOURCES:
        L.append(f"  {ds}/")
        L.append("    train/<class>/   valid/<class>/   test/<class>/")
    L += ["  split_manifest.csv     every photo: raw source -> destination, split, group, source dataset, license",
          f"  {ac.DROPPED_FILE_NAME}    classes left out (training and evaluation skip them)" if dropped else None,
          "  bad_images.txt         (written later by check_dataset.py) photos training skips",
          "  README.md              this file", "```", ""]
    L = [l for l in L if l is not None]
    kept = [c for c in ac.DISEASE_NAMES if c not in dropped]
    L += [f"## Classes ({len(kept)})", "",
          "| # | Class | Crop | Dataset folder | Train | Valid | Test | Total | of which extra |",
          "|---|---|---|---|---:|---:|---:|---:|---:|"]
    tot = Counter()
    for i, c in enumerate(kept, 1):
        ds = dataset_of_class(c)
        tr, va, te = (counts[(ds, c, sp)] for sp in ac.SPLITS)
        tot.update(train=tr, valid=va, test=te)
        L.append(f"| {i} | {c} | {ac.crop_of_class(c)} | {ds} | {tr} | {va} | {te} | {tr + va + te} | "
                 f"{extra_by_class[c] or ''} |")
    L += [f"| | **Total** | | | **{tot['train']}** | **{tot['valid']}** | **{tot['test']}** | "
          f"**{sum(tot.values())}** | **{sum(extra_by_class.values())}** |", ""]
    if dropped:
        L += ["## Classes left out", "",
              "These classes had too few real photos to learn or test reliably, so the model doesn't predict them:", ""]
        L += [f"- {c}" for c in sorted(dropped)] + [""]
    L += ["## How the splits were made", "",
          "- Byte-identical duplicates were removed (inside each class, and every extra photo against all other photos).",
          "- Each photo and its rotated or flipped copies (e.g. `ROTATE90-x.jpg`, `FLIPV-x.jpg`) form one group, and a "
          "whole group goes into one split, so no photo leaks from train into valid or test.",
          "- Valid and test hold only the original photo of each group; the copies stay in train.",
          f"- Each class is split {1 - args.valid - args.test:.0%} / {args.valid:.0%} / {args.test:.0%} "
          f"(train / valid / test) by group, with a fixed random seed ({args.seed}). Extra photos are split the same "
          "way on their own, so every split gets its share of them.",
          "- Rice `aug_*` photos were " + ("left out: they are augmented copies whose originals can't be traced, and "
          "training does its own augmentation." if args.rice_aug == "exclude" else "kept in train only."),
          "- The nested duplicate copy `archive/PlantVillage/PlantVillage/` was ignored.",
          "- Valid decides when training stops and which run is best; test is used only for the final scores.", ""]
    L += ["## Photo size", ""]
    if args.max_side:
        L += [f"Photos with a side longer than {args.max_side} px were rotated upright (EXIF), converted to RGB and "
              f"shrunk with a Lanczos filter so their longest side is {args.max_side} px, then saved as quality-95 "
              "JPEGs. Smaller photos were copied unchanged. The model looks at 224x224 pixels, so nothing it uses "
              "is lost. Duplicates were found on the original files.", ""]
    else:
        L += ["Photos were copied unchanged.", ""]
    L += ["## Sources and licenses", "", "| Source | License | Photos here |", "|---|---|---:|"]
    for name, n in by_source.most_common():
        info = src_info.get(name, UNKNOWN_SOURCE)
        label = f"[{name}]({info['url']})" if info.get("url") else name
        L.append(f"| {label} | {info['license']} | {n} |")
    L += ["", "Check each license before publishing the photos or the model. CC BY 4.0 needs credit to the authors.",
          "`split_manifest.csv` gives the source and license of every single photo.", ""]
    (out / "README.md").write_text("\n".join(L), encoding="utf-8")


write_readme()
print(f"\nCopied {len(plan)} photos into {out}. Manifest: {manifest}. Description: {out / 'README.md'}")
print("Next: python Codes/check_dataset.py --full")
