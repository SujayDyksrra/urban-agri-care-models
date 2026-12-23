"""Ingest Mendeley 93h9p62kg4 "Tomato leaf diseases" (Bangladesh field photos, iPhone 11, CC BY 4.0), downloaded by the owner.

    ~/UrbanAgriCare_local/collect-venv/bin/python Codes/rw_bdtomato_zip.py "~/Downloads/Tomato leaf diseases.zip"

Split by SHOOTING SESSION: photos are numbered IMG_NNNN in camera order; a gap of more than GAP numbers starts a new
group (one plant / spot), and long sessions are cut into blocks of CHUNK photos. Whole groups go to one side; about 40% of each class's photos go to test.
Leaf Miner, Insect Damage and Cercospora leaf mold are not among the app's classes and are skipped.
  test  -> field_sources/mendeley_bd_tomato/<class>/ + manifest.csv   (picked up by rw_assemble.py)
  train -> field_train/mendeley_bd_tomato/<class>/ + field_train_bdtomato.csv
Training photos within 10 bits (pHash) of any test photo are dropped.
"""
from __future__ import annotations

import csv
import random
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rw_collect as R  # noqa: E402
from leak_check import hashes, near_matches  # noqa: E402

NAME = "mendeley_bd_tomato"
MAP = {"Spider Mites": "Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato Leaf Curl Virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
       "Bacterial Spot": "Tomato_Bacterial_spot", "Early Blight": "Tomato_Early_blight", "Late Blight": "Tomato_Late_blight",
       "Leaf Mold": "Tomato_Leaf_Mold", "Healthy": "Tomato_healthy"}
PAGE = "https://data.mendeley.com/datasets/93h9p62kg4/1"
CREDIT = "Tomato leaf diseases, Mendeley Data 93h9p62kg4 v1 (Khagan/Charabag, Bangladesh; iPhone 11; labelled by professionals)"
RW = Path("~/UrbanAgriCare_local/realworld").expanduser()
TEST_SHARE, GAP, CHUNK = 0.4, 3, 20


def num(member):
    m = re.search(r"IMG_(\d+)", member)
    return int(m.group(1)) if m else 0


def main():
    z = Path(sys.argv[1]).expanduser()
    zf = zipfile.ZipFile(z)
    rows = []
    for n in zf.namelist():
        if n.startswith("__MACOSX") or not n.lower().endswith(".jpg"):
            continue
        src = n.split("/")[-2]
        if src in MAP:
            rows.append({"member": n, "src": src, "cls": MAP[src]})
    rng = random.Random(42)
    for cls in sorted({r["cls"] for r in rows}):
        rs = sorted((r for r in rows if r["cls"] == cls), key=lambda r: num(r["member"]))
        groups, g, last = defaultdict(list), 0, None
        for r in rs:
            k = num(r["member"])
            # a new group at a numbering gap, or every CHUNK photos inside one long session (photos further apart in the
            # camera roll are different plants; near copies across the split are removed below by pHash)
            if last is not None and (k - last > GAP or len(groups[f"session{g:03d}"]) >= CHUNK):
                g += 1
            last = k
            r["group"] = f"session{g:03d}"
            groups[r["group"]].append(r)
        order = sorted(groups)
        rng.shuffle(order)
        got = 0
        for gname in order:
            split = "test" if got < TEST_SHARE * len(rs) else "train"
            got += len(groups[gname]) if split == "test" else 0
            for r in groups[gname]:
                r["split"] = split
        print(f"{cls}: {len(rs)} photos, {len(groups)} sessions, {got} test")
    for r in rows:
        base = (R.OUT / NAME) if r["split"] == "test" else (RW / "field_train" / NAME)
        dest = base / r["cls"] / f"{NAME}_{Path(r['member']).stem.replace('%02d', '')}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            R.save_small(zf.read(r["member"]), dest)
        r["path"] = str(dest)
    test = [r for r in rows if r["split"] == "test"]
    th = np.array([hashes(r["path"])[1] for r in test], dtype=np.uint64)
    keep, dropped = [], 0
    for r in rows:
        if r["split"] != "train":
            continue
        _, d = near_matches(np.array([hashes(r["path"])[1]], dtype=np.uint64), th, 10)
        if d[0] <= 10:
            dropped += 1
            Path(r["path"]).unlink()
            continue
        keep.append(r)
    print(f"test {len(test)}, train kept {len(keep)}, dropped as close to test {dropped}")
    with open(R.OUT / NAME / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "source", "source_page", "mirror", "source_item", "licence", "credit", "label_evidence"])
        w.writeheader()
        for r in test:
            w.writerow({"path": r["path"], "class": r["cls"], "source": NAME, "source_page": PAGE, "mirror": "",
                        "source_item": f"{z.name}:{r['member']}", "licence": "CC BY 4.0", "credit": CREDIT,
                        "label_evidence": f"in the dataset's '{r['src']}' folder (labelled by professionals); {r['group']}"})
    with open(RW / "field_train_bdtomato.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "source", "source_item", "label_evidence", "day"])
        w.writeheader()
        for r in keep:
            w.writerow({"path": r["path"], "class": r["cls"], "source": NAME, "source_item": f"{z.name}:{r['member']}",
                        "label_evidence": r["src"], "day": r["group"]})


if __name__ == "__main__":
    main()
