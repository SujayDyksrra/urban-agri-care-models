"""Leakage check: is any test / real-world photo the same as (or a near copy of) a training or validation photo?

    ~/UrbanAgriCare_local/collect-venv/bin/python Codes/leak_check.py --out evaluation_results/v4_accuracy_check/leakage.json \
        --set clean_test=~/UrbanAgriCare_local/Datasets_v3/*/test --set field=~/UrbanAgriCare_local/realworld/field_sources/* ...

Reference = every photo in Datasets_v3/*/train and */valid (what v3, run 1 and run 2 learned from).
  exact: same md5 of the file bytes
  near:  perceptual hash (pHash, 64 bit) within --near bits (default 6), which catches resized, re-encoded
         and lightly edited copies
Also reports near copies between the named sets (e.g. field photos vs PlantDoc).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def files(patterns):
    out = []
    for pat in patterns:
        for root in sorted(glob.glob(str(Path(pat).expanduser()))):
            out += sorted(str(p) for p in Path(root).rglob("*") if p.suffix.lower() in EXTS and "/_cache/" not in str(p))
    return out


def hashes(path):
    import imagehash
    from PIL import Image

    data = Path(path).read_bytes()
    try:
        with Image.open(path) as im:
            ph = int(str(imagehash.phash(im.convert("RGB"))), 16)
    except Exception:
        ph = None
    return hashlib.md5(data).hexdigest(), ph


def hash_all(paths, cache):
    cached = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [p for p in paths if p not in cached]
    with ProcessPoolExecutor() as ex:
        for p, h in zip(todo, ex.map(hashes, todo, chunksize=64)):
            cached[p] = h
    cache.write_text(json.dumps(cached))
    return {p: cached[p] for p in paths}


def popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def near_matches(q, ref, max_bits):
    """For each query hash, the index of the closest reference hash and its distance."""
    best_i = np.full(len(q), -1)
    best_d = np.full(len(q), 99)
    for s in range(0, len(q), 256):
        d = popcount64(np.bitwise_xor(q[s:s + 256, None], ref[None, :])).astype(np.int16)
        best_i[s:s + 256] = d.argmin(1)
        best_d[s:s + 256] = d.min(1)
    return best_i, best_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", action="append", required=True, help="name=glob[,glob]")
    ap.add_argument("--ref", nargs="+", default=["~/UrbanAgriCare_local/Datasets_v3/*/train", "~/UrbanAgriCare_local/Datasets_v3/*/valid"])
    ap.add_argument("--near", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="~/UrbanAgriCare_local/realworld/hash_cache.json")
    a = ap.parse_args()
    cache = Path(a.cache).expanduser()
    ref_paths = files(a.ref)
    sets = {s.split("=", 1)[0]: files(s.split("=", 1)[1].split(",")) for s in a.set}
    allh = hash_all(ref_paths + [p for v in sets.values() for p in v], cache)
    ref_md5 = {}
    for p in ref_paths:
        ref_md5.setdefault(allh[p][0], p)
    ref_ok = [p for p in ref_paths if allh[p][1] is not None]
    ref_ph = np.array([allh[p][1] for p in ref_ok], dtype=np.uint64)
    report = {"reference_photos": len(ref_paths), "near_bits": a.near, "sets": {}, "between_sets": {}}
    for name, paths in sets.items():
        exact = [(p, ref_md5[allh[p][0]]) for p in paths if allh[p][0] in ref_md5]
        ok = [p for p in paths if allh[p][1] is not None]
        q = np.array([allh[p][1] for p in ok], dtype=np.uint64)
        bi, bd = near_matches(q, ref_ph, a.near) if len(q) else ([], [])
        near = [(p, ref_ok[i], int(d)) for p, i, d in zip(ok, bi, bd) if d <= a.near]
        report["sets"][name] = {"photos": len(paths), "exact": len(exact), "near": len(near),
                                "exact_pairs": exact, "near_pairs": near}
        print(f"{name}: {len(paths)} photos, {len(exact)} exact and {len(near)} near copies of training/validation photos", flush=True)
    names = list(sets)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            qx = [p for p in sets[x] if allh[p][1] is not None]
            qy = [p for p in sets[y] if allh[p][1] is not None]
            if not qx or not qy:
                continue
            bi, bd = near_matches(np.array([allh[p][1] for p in qx], dtype=np.uint64),
                                  np.array([allh[p][1] for p in qy], dtype=np.uint64), a.near)
            pairs = [(p, qy[j], int(d)) for p, j, d in zip(qx, bi, bd) if d <= a.near]
            report["between_sets"][f"{x}~{y}"] = {"near": len(pairs), "pairs": pairs}
            if pairs:
                print(f"{x} vs {y}: {len(pairs)} near copies", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
