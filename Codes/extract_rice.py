"""Copy the 6 rice classes out of the Mendeley rice zip without unzipping it.

The download is a zip that holds one stored (uncompressed) zip, so the inner
zip is read straight from the outer one. Only the "Rice disease leaf" Train and
Test photos are used (the "augumention" folder repeats them with edits).
Photos already in Rice_Leaf_AUG (same bytes) are skipped. Each photo is shrunk
to --max-side and written as DATASET/extra/<class>/mdl_zfwkkdj6dk_<hash>.jpg.
Nothing is deleted; files already there are left alone.
"""
import argparse, hashlib, io, os, random, shutil, sys, zipfile
from PIL import Image, ImageOps

MAP = {
    "bacterial leaf blight": "Bacterial Leaf Blight", "bacterial_leaf_blight": "Bacterial Leaf Blight",
    "brown spot": "Brown Spot", "brown_spot": "Brown Spot",
    "healthy": "Healthy Rice Leaf",
    "leaf blast": "Leaf Blast", "leaf_blast": "Leaf Blast",
    "leaf scald": "Leaf scald", "leaf_scald": "Leaf scald",
    "sheath blight": "Sheath Blight", "sheath_blight": "Sheath Blight",
}
PREFIX = "mdl_zfwkkdj6dk_"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--raw", required=True, help="raw DATASET folder")
    ap.add_argument("--per-class", type=int, default=1200)
    ap.add_argument("--max-side", type=int, default=800)
    ap.add_argument("--min-free-gb", type=float, default=3.0)
    a = ap.parse_args()

    known = set()
    aug = os.path.join(a.raw, "Rice_Leaf_AUG")
    for c in os.listdir(aug):
        d = os.path.join(aug, c)
        if not os.path.isdir(d):
            continue
        for f in os.listdir(d):
            if not f.startswith("aug_"):
                with open(os.path.join(d, f), "rb") as fh:
                    known.add(hashlib.sha1(fh.read()).hexdigest())
    print("known rice originals:", len(known), flush=True)

    outer = zipfile.ZipFile(a.zip)
    inner = zipfile.ZipFile(outer.open(outer.infolist()[0]))
    by_class = {}
    for i in inner.infolist():
        parts = i.filename.split("/")
        if i.is_dir() or len(parts) < 5 or parts[1] != "Rice disease leaf":
            continue
        if not parts[-1].lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        cls = MAP.get(parts[3].lower())
        if cls:
            by_class.setdefault(cls, []).append(i)

    total = 0
    for cls in sorted(by_class):
        items = sorted(by_class[cls], key=lambda x: x.filename)
        random.Random(f"rice:{cls}").shuffle(items)
        out = os.path.join(a.raw, "extra", cls)
        os.makedirs(out, exist_ok=True)
        have = len([f for f in os.listdir(out) if f.startswith(PREFIX)])
        added = dup = bad = 0
        for i in items:
            if have + added >= a.per_class:
                break
            if shutil.disk_usage(out).free < a.min_free_gb * 1e9:
                print("STOP: disk below", a.min_free_gb, "GB", flush=True)
                sys.exit(2)
            data = inner.read(i)
            h = hashlib.sha1(data).hexdigest()
            if h in known:
                dup += 1
                continue
            known.add(h)
            dest = os.path.join(out, PREFIX + h[:16] + ".jpg")
            if os.path.exists(dest):
                continue
            try:
                im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
                im.thumbnail((a.max_side, a.max_side), Image.LANCZOS)
                im.save(dest, quality=92)
                added += 1
            except Exception as e:
                bad += 1
        total += added
        print(f"{cls}: added {added} (already there {have}, same as Rice_Leaf_AUG {dup}, unreadable {bad}, available {len(items)})", flush=True)
    print("TOTAL added", total, flush=True)


if __name__ == "__main__":
    main()
