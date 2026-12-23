"""Build the run-3 TRAINING pool of real field photos, kept apart from the real-world test set.

    ~/UrbanAgriCare_local/collect-venv/bin/python Codes/rw_trainpool.py [--per-class 300]

* Only photos that are NOT in field_test, from five sources: hf_rice_bd, hf_potato_peru, hf_chilli_chilcv,
  plantwild, hf_tomato_westjava. No PlantDoc photo is used (the app's field head is trained on PlantDoc).
* These sources are never used here (test only): zen_paddy, zen_chilli_hawassa, zen_potato_tz, hf_tomato_abudhabi,
  hf_tomato_spidermite, hf_chilli_cold, hf_chilli_srilanka, commons/EWS/Pacific Pests.
* Any pool photo within 10 bits (pHash) of a field_test or PlantDoc photo is dropped.
* 15% of the pool (by near-duplicate group) becomes field_valid.csv, used only to pick the best epoch.
Writes ~/UrbanAgriCare_local/realworld/field_train/<source>/<class>/*.jpg (512 px), field_train.csv, field_valid.csv,
and evaluation_results/v4_accuracy_check/run3_trainpool.csv (every training photo with its source).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rw_collect as R  # noqa: E402  (forces IPv4 too)
from leak_check import hashes, near_matches  # noqa: E402

RW = Path("~/UrbanAgriCare_local/realworld").expanduser()
OUT = RW / "field_train"
EVAL = Path(__file__).resolve().parents[1] / "evaluation_results" / "v4_accuracy_check"
NEAR = 10


def save512(data, dest):
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((512, 512))
        dest.parent.mkdir(parents=True, exist_ok=True)
        im.save(dest, quality=90)
    return dest


def used_items(source):
    m = R.OUT / source / "manifest.csv"
    return {r["source_item"] for r in csv.DictReader(open(m, encoding="utf-8"))} if m.exists() else set()


def pool_hf(name, per_class, seed):
    import pyarrow.parquet as pq

    cfg = R.SOURCES[name]
    used = {re.match(r"(\S+#\d+)", s).group(1) for s in used_items(name)}
    rows = []
    for shard in (cfg.get("shards") or R.hf_shards(cfg["repo"]))[: cfg.get("max_shards")]:
        local = R.download(f"https://huggingface.co/datasets/{cfg['repo']}/resolve/main/{shard}", R.CACHE / cfg["repo"] / shard)
        t = pq.read_table(local)
        labs = t.column("label").to_pylist()
        for i, lab in enumerate(labs):
            src = cfg["labels"][lab]
            if src in cfg["mapping"] and f"{shard}#{i}" not in used:
                rows.append((shard, i, cfg["mapping"][src], src))
    random.Random(seed).shuffle(rows)
    out, taken = [], Counter()
    tables = {}
    for shard, i, cls, src in rows:
        if taken[cls] >= per_class:
            continue
        if shard not in tables:
            tables[shard] = pq.read_table(R.CACHE / cfg["repo"] / shard, columns=["image"]).column("image")
        dest = OUT / name / cls / f"{name}_{shard.split('/')[-1].split('.')[0]}_{i}.jpg"
        try:
            if not dest.exists():
                save512(tables[shard][i].as_py()["bytes"], dest)
        except Exception:
            continue
        taken[cls] += 1
        out.append({"path": str(dest), "class": cls, "source": name, "source_item": f"{shard}#{i}", "label_evidence": src})
    return out


def pool_plantwild(per_class, seed):
    cfg = R.SOURCES["plantwild"]
    used = {s.split(" ")[0] for s in used_items("plantwild")}
    samples = json.loads(Path(cfg["meta"]).read_text())["samples"]
    by = defaultdict(list)
    for s in samples:
        lab = s["ground_truth"]["label"]
        if lab in cfg["mapping"] and s["filepath"] not in used:
            by[cfg["mapping"][lab]].append(s)
    out = []
    for cls, items in sorted(by.items()):
        items.sort(key=lambda s: s["filepath"])
        random.Random(seed).shuffle(items)
        items = items[:per_class]
        dest_of = lambda s: OUT / "plantwild" / cls / ("plantwild_" + s["filepath"].replace("data/", "").replace("/", "_").rsplit(".", 1)[0] + ".jpg")  # noqa: E731
        jobs = [(f"https://huggingface.co/datasets/{cfg['repo']}/resolve/main/{s['filepath']}", dest_of(s)) for s in items]
        ok = fetch512(jobs)
        out += [{"path": str(dest_of(s)), "class": cls, "source": "plantwild", "source_item": s["filepath"],
                 "label_evidence": s["ground_truth"]["label"]} for s in items if dest_of(s) in ok]
        print(f"  plantwild {cls}: {sum(1 for s in items if dest_of(s) in ok)}", flush=True)
    return out


def fetch512(jobs, workers=8):
    from concurrent.futures import ThreadPoolExecutor

    import requests

    def one(job):
        url, dest = job
        if dest.exists():
            return dest
        try:
            r = requests.get(url, headers=R.UA, timeout=(15, 90))
            r.raise_for_status()
            return save512(r.content, dest)
        except Exception:
            return None

    with ThreadPoolExecutor(workers) as ex:
        return {d for d in ex.map(one, jobs) if d}


def pool_westjava(per_class, seed):
    import requests

    cfg = R.SOURCES["hf_tomato_westjava"]
    used = used_items("hf_tomato_westjava")
    by = defaultdict(list)
    for top in cfg["folders"]:
        for sub in requests.get(f"https://huggingface.co/api/datasets/{cfg['repo']}/tree/main/{top}", headers=R.UA, timeout=60).json():
            label = sub["path"].split("/")[-1]
            if sub["type"] != "directory" or label not in cfg["mapping"]:
                continue
            files = requests.get(f"https://huggingface.co/api/datasets/{cfg['repo']}/tree/main/{sub['path']}", headers=R.UA, timeout=60).json()
            by[cfg["mapping"][label]] += [(f["path"], label) for f in files if f["type"] == "file"
                                          and f["path"].lower().endswith(R.IMG_EXT) and f["path"] not in used]
    out = []
    for cls, items in sorted(by.items()):
        items.sort()
        random.Random(seed).shuffle(items)
        items = items[:per_class]
        dest_of = lambda p: OUT / "hf_tomato_westjava" / cls / ("westjava_" + p.replace("/", "_").rsplit(".", 1)[0] + ".jpg")  # noqa: E731
        ok = fetch512([(f"https://huggingface.co/datasets/{cfg['repo']}/resolve/main/{p}", dest_of(p)) for p, _ in items])
        out += [{"path": str(dest_of(p)), "class": cls, "source": "hf_tomato_westjava", "source_item": p, "label_evidence": lab}
                for p, lab in items if dest_of(p) in ok]
        print(f"  westjava {cls}: {sum(1 for p, _ in items if dest_of(p) in ok)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    rows = []
    for name in ("hf_rice_bd", "hf_potato_peru", "hf_chilli_chilcv"):
        got = pool_hf(name, a.per_class, a.seed)
        print(f"{name}: {len(got)} {dict(Counter(r['class'] for r in got))}", flush=True)
        rows += got
    rows += pool_plantwild(a.per_class, a.seed)
    rows += pool_westjava(a.per_class, a.seed)

    # Drop anything close to a test photo (field_test or any PlantDoc photo).
    cache_file = RW / "hash_cache.json"
    cache = json.loads(cache_file.read_text())
    test_paths = [str(Path(r["original"]).expanduser()) for r in csv.DictReader(open(EVAL / "field_manifest.csv", encoding="utf-8"))]
    for s in ("plantdoc_test", "plantdoc_train"):
        test_paths += [r["path"] for r in csv.DictReader(open(R.OUT / s / "manifest.csv", encoding="utf-8"))]
    test_h = np.array([cache[p][1] for p in test_paths if p in cache and cache[p][1] is not None], dtype=np.uint64)
    print(f"test photos with hashes: {len(test_h)} of {len(test_paths)}")
    ph = []
    for r in rows:
        h = hashes(r["path"])[1]
        ph.append(h)
    keep, dropped = [], 0
    for r, h in zip(rows, ph):
        if h is None:
            continue
        _, d = near_matches(np.array([h], dtype=np.uint64), test_h, NEAR)
        if d[0] <= NEAR:
            dropped += 1
            continue
        r["phash"] = h
        keep.append(r)
    print(f"pool {len(rows)}, dropped {dropped} close to a test photo, kept {len(keep)}")

    # Near-duplicate groups inside the pool, then a 15% group split for validation.
    hs = np.array([r["phash"] for r in keep], dtype=np.uint64)
    group = list(range(len(keep)))
    for i in range(len(keep)):
        _, d = (None, None)
        x = np.bitwise_xor(hs[i], hs[i + 1:])
        from leak_check import popcount64
        for j in np.nonzero(popcount64(x) <= 6)[0] + i + 1:
            group[j] = group[i]
    rng = random.Random(a.seed)
    gids = sorted(set(group))
    valid_g = set(rng.sample(gids, int(0.15 * len(gids))))
    for r, g in zip(keep, group):
        r["split"] = "valid" if g in valid_g else "train"
    for split in ("train", "valid"):
        with open(RW / f"field_{split}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["path", "class", "source", "source_item", "label_evidence"])
            w.writeheader()
            for r in keep:
                if r["split"] == split:
                    w.writerow({k: r[k] for k in w.fieldnames})
    with open(EVAL / "run3_trainpool.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "class", "source", "source_item", "label_evidence"])
        w.writeheader()
        for r in keep:
            w.writerow({k: r[k] for k in w.fieldnames})
    c = Counter((r["class"], r["split"]) for r in keep)
    for cls in sorted({r["class"] for r in keep}):
        print(f"  {cls}: train {c[(cls, 'train')]}, valid {c[(cls, 'valid')]}")


if __name__ == "__main__":
    main()
