"""Check the Datasets folder before training. Run this first.

    python Codes/check_dataset.py                # quick: layout, class names, counts
    python Codes/check_dataset.py --full         # also opens every photo and finds duplicates

It checks that:
  * Datasets/ has Chilli_Cleaned, Rice_Cleaned_Complete and PlantVillage_Cleaned,
    each with train/ valid/ test/ and the same class folders in each split
  * the 29 class folders match the names the app's backend uses
  * every class has photos in every split (and warns about very small classes)
With --full it also:
  * opens every photo with TensorFlow (as training will) and lists broken ones
  * finds the same photo in two splits (that inflates test accuracy) or in two
    classes (a labelling mistake)
  * counts photos with an EXIF rotation tag (phone photos that may load sideways)

Broken photos and test/valid copies of training photos are written to
Datasets/bad_images.txt. Training and evaluation skip every path in that file,
so nothing has to be deleted. Delete the file to undo.
The full report goes to evaluation_results/dataset_check.txt.
"""
import argparse
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import agri_common as ac

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data", default=str(ac.DEFAULT_DATA_DIR), help="Datasets folder (default: <repo>/Datasets)")
ap.add_argument("--full", action="store_true", help="open every photo and look for duplicates (a few minutes)")
ap.add_argument("--report", default=str(ac.PROJECT / "evaluation_results" / "dataset_check.txt"),
                help="where to save the report")
ap.add_argument("--min-per-class", type=int, default=20, help="warn when a class has fewer training photos")
args = ap.parse_args()
data_dir = Path(args.data).resolve()

lines = []
def say(s=""):
    print(s)
    lines.append(s)

if not data_dir.is_dir():
    sys.exit(f"No Datasets folder at {data_dir}. Unzip the datasets there, or pass --data <folder>.")

classes = ac.dataset_classes(data_dir)  # exits with a clear message on layout problems
say(f"Datasets folder: {data_dir}")
names = ac.class_names_for("disease", data_dir)
dropped = sorted(ac.read_dropped(data_dir))
say(f"Layout OK: 3 datasets, train/valid/test each, {len(names)} classes matching the backend"
    + (f" ({len(dropped)} dropped: {', '.join(dropped)})" if dropped else "") + ".\n")

excluded_before = ac.read_excludes(data_dir)
if excluded_before:
    say(f"Note: {len(excluded_before)} photos are already listed in {ac.EXCLUDE_FILE_NAME} and are skipped.\n")

# Counts per class and split
counts = {s: Counter() for s in ac.SPLITS}
files = {s: ac.list_split(data_dir, s, "disease") for s in ac.SPLITS}
for s in ac.SPLITS:
    for d in files[s].disease:
        counts[s][d] += 1

warnings = []
say(f"{'class':45s} {'crop':7s} {'train':>6s} {'valid':>6s} {'test':>6s}")
for c in names:
    say(f"{c:45s} {ac.crop_of_class(c):7s} {counts['train'][c]:6d} {counts['valid'][c]:6d} {counts['test'][c]:6d}")
    for s in ac.SPLITS:
        if counts[s][c] == 0:
            warnings.append(f"ERROR: {c} has no photos in {s}/")
    if 0 < counts["train"][c] < args.min_per_class:
        warnings.append(f"{c} has only {counts['train'][c]} training photos; accuracy on it will be shaky")
few_test = [c for c in names if 0 < counts["test"][c] < 10]
if few_test:
    warnings.append(f"{len(few_test)} classes have fewer than 10 test photos, so their test scores are noisy: "
                    + ", ".join(few_test[:8]) + (" ..." if len(few_test) > 8 else ""))
totals = {s: sum(counts[s].values()) for s in ac.SPLITS}
say(f"{'TOTAL':53s} {totals['train']:6d} {totals['valid']:6d} {totals['test']:6d}")
tr = counts["train"]
if min(tr.values() or [0]):
    ratio = max(tr.values()) / min(tr.values())
    say(f"\nLargest / smallest training class: {ratio:.0f}x "
        "(train.py balances this with class weights)")

new_excludes = []
if args.full:
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")
    from PIL import Image

    say("\nOpening every photo (this takes a few minutes)...")
    by_hash = defaultdict(list)
    broken, rotated, tiny = [], 0, []
    all_items = [(s, p, d) for s in ac.SPLITS for p, d in zip(files[s].paths, files[s].disease)]
    for n, (s, p, d) in enumerate(all_items, 1):
        data = Path(p).read_bytes()
        by_hash[hashlib.md5(data).hexdigest()].append((s, d, p))
        try:
            img = tf.io.decode_image(data, channels=3, expand_animations=False)
            h, w = int(img.shape[0]), int(img.shape[1])
            if min(h, w) < 64:
                tiny.append(p)
        except Exception:
            broken.append(p)
            continue
        try:
            with Image.open(p) as im:
                if im.getexif().get(0x0112, 1) not in (1, None):
                    rotated += 1
        except Exception:
            pass
        if n % 2000 == 0:
            print(f"  {n}/{len(all_items)}")

    say(f"Broken photos (TensorFlow can't open them): {len(broken)}")
    for p in broken[:20]:
        say(f"  {p}")
    new_excludes += broken
    if tiny:
        warnings.append(f"{len(tiny)} photos are smaller than 64 px on a side, e.g. {tiny[0]}")
    if rotated:
        warnings.append(f"{rotated} photos carry an EXIF rotation tag. Training reads them unrotated while the "
                        "app rotates them; flips/rotations in augmentation cover most of this")

    cross_split, cross_class = [], []
    for h, items in by_hash.items():
        if len(items) < 2:
            continue
        if len({d for _, d, _ in items}) > 1:
            cross_class.append(items)
        if len({s for s, _, _ in items}) > 1:
            cross_split.append(items)
            # keep the training copy, skip the valid/test copies
            keep = "train" if any(s == "train" for s, _, _ in items) else "valid"
            new_excludes += [p for s, _, p in items if s != keep]
    say(f"Same photo in two splits (leaks into test results): {len(cross_split)} groups")
    for items in cross_split[:10]:
        say("  " + "  |  ".join(f"{s}/{d}" for s, d, _ in items))
    say(f"Same photo in two different classes (labelling mistake): {len(cross_class)} groups")
    for items in cross_class[:10]:
        say("  " + "  |  ".join(f"{s}/{d}: {Path(p).name}" for s, d, p in items))
    if cross_class:
        warnings.append("Some identical photos sit in different class folders; fix those labels by hand")

if warnings:
    say("\nWarnings:")
    for w in warnings:
        say(f"  - {w}")

if new_excludes:
    rel = sorted({str(Path(p).resolve().relative_to(data_dir)) for p in new_excludes}
                 | {str(Path(p).relative_to(data_dir)) for p in excluded_before})
    (data_dir / ac.EXCLUDE_FILE_NAME).write_text(
        "# Skipped by train.py and evaluate.py (written by check_dataset.py). Delete this file to undo.\n"
        + "\n".join(rel) + "\n", encoding="utf-8")
    say(f"\nWrote {len(rel)} paths to {data_dir / ac.EXCLUDE_FILE_NAME}; training and evaluation will skip them.")

errors = [w for w in warnings if w.startswith("ERROR")]
say("\nResult: " + ("NOT READY, fix the errors above." if errors else
                    "READY to train." + ("" if args.full else " (Run with --full once for the deeper checks.)")))
out = Path(args.report)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
sys.exit(1 if errors else 0)
