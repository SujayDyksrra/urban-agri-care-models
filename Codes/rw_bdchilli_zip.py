"""Ingest the Bangladesh smartphone chilli zips (Mendeley wzc6r6w5w5 v3, CC BY 4.0) downloaded by the owner.

    ~/UrbanAgriCare_local/collect-venv/bin/python Codes/rw_bdchilli_zip.py ~/Downloads/Anthracnose.zip "~/Downloads/Cercospora Leaf Spot.zip"

Split by CAPTURE DAY (from the file name IMG_YYYYMMDD_hhmmss): whole days go to test, the rest to training, so no
plant photographed in one session is on both sides. About 40% of each class's photos (whole days) go to test.
  test  -> field_sources/mendeley_bd_chilli/<class>/ + manifest.csv   (picked up by rw_assemble.py)
  train -> field_train/mendeley_bd_chilli/<class>/ + field_train_bdchilli.csv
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

NAME = "mendeley_bd_chilli"
MAP = {"Anthracnose": "Chilli__Anthracnos", "Cercospora Leaf Spot": "Chilli__Leaf_Spot"}
PAGE = "https://data.mendeley.com/datasets/wzc6r6w5w5/3"
CREDIT = ("Chili Leaf Disease Dataset: Annotated Smartphone Images of Anthracnose, Cercospora Leaf Spot, Leaf Curl Disease, "
          "and Healthy Leaves in Bangladesh, Mendeley Data wzc6r6w5w5 v3")
SHA = {"Anthracnose.zip": "1b6c40cad067d9e65760affef739c7dbac4f22c11cad8d0bd94a9eb2987de9ef",
       "Cercospora Leaf Spot.zip": "e09dfd1c7b0e2978946c4a6941fc67154fa3a9ed57f69656d52172f5eeda1d44"}
RW = Path("~/UrbanAgriCare_local/realworld").expanduser()
TEST_SHARE = 0.4
GAP = 60


def main():
    rows = []
    for z in sys.argv[1:]:
        z = Path(z).expanduser()
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                n = info.filename
                if n.startswith("__MACOSX") or not n.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                top = n.split("/")[0]
                cls = MAP[top]
                m = re.search(r"(20\d{6})_(\d{6})", n)
                day = m.group(1) if m else "unknown"
                rows.append({"zip": z, "member": n, "cls": cls, "src": top, "day": day})
    # All photos were taken on one day, so group by shooting burst instead: sorted by capture time, a gap of more than
    # GAP seconds starts a new group (one plant / spot). Whole groups go to one side.
    def secs(r):
        m = re.search(r"20\d{6}_(\d{2})(\d{2})(\d{2})", r["member"])
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) if m else 0

    rng = random.Random(42)
    by = defaultdict(lambda: defaultdict(list))
    for cls in {r["cls"] for r in rows}:
        rs = sorted((r for r in rows if r["cls"] == cls), key=secs)
        g, last = 0, None
        for r in rs:
            s = secs(r)
            if last is not None and s - last > GAP:
                g += 1
            last = s
            r["group"] = f"{r['day']}-burst{g:03d}"
            by[cls][r["group"]].append(r)
    for cls, days in by.items():
        order = sorted(days)
        rng.shuffle(order)
        total, got = sum(len(v) for v in days.values()), 0
        for d in order:
            split = "test" if got < TEST_SHARE * total else "train"
            got += len(days[d]) if split == "test" else 0
            for r in days[d]:
                r["split"] = split
        print(cls, len(days), "bursts;", sum(len(v) for v in days.values() if v[0]["split"] == "test"), "test photos")
    # extract
    zips = {}
    for i, r in enumerate(rows):
        base = (R.OUT / NAME) if r["split"] == "test" else (RW / "field_train" / NAME)
        dest = base / r["cls"] / f"{NAME}_{Path(r['member']).stem}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            zf = zips.setdefault(r["zip"], zipfile.ZipFile(r["zip"]))
            R.save_small(zf.read(r["member"]), dest)
        r["path"] = str(dest)
    # drop training photos close to any test photo of this source
    test = [r for r in rows if r["split"] == "test"]
    th = np.array([hashes(r["path"])[1] for r in test], dtype=np.uint64)
    keep_train, dropped = [], 0
    for r in rows:
        if r["split"] != "train":
            continue
        _, d = near_matches(np.array([hashes(r["path"])[1]], dtype=np.uint64), th, 10)
        if d[0] <= 10:
            dropped += 1
            Path(r["path"]).unlink()
            continue
        keep_train.append(r)
    print(f"test {len(test)}, train kept {len(keep_train)}, train dropped as close to test {dropped}")
    with open(R.OUT / NAME / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "source", "source_page", "mirror", "source_item", "licence", "credit", "label_evidence"])
        w.writeheader()
        for r in test:
            w.writerow({"path": r["path"], "class": r["cls"], "source": NAME, "source_page": PAGE, "mirror": "",
                        "source_item": f"{r['zip'].name}:{r['member']}", "licence": "CC BY 4.0", "credit": CREDIT,
                        "label_evidence": f"in the dataset's '{r['src']}' folder (labelled by the authors); captured {r['day']}, burst {r['group']}"})
    with open(RW / "field_train_bdchilli.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "source", "source_item", "label_evidence", "day"])
        w.writeheader()
        for r in keep_train:
            w.writerow({"path": r["path"], "class": r["cls"], "source": NAME, "source_item": f"{r['zip'].name}:{r['member']}",
                        "label_evidence": r["src"], "day": r["group"]})


if __name__ == "__main__":
    main()
