"""Assemble the final real-world TEST set from the collected sources, after the leakage check.

    ~/UrbanAgriCare_local/collect-venv/bin/python Codes/rw_assemble.py

1. Runs leak_check.py: every collected photo vs every photo the models learned from (Datasets_v3 train + valid,
   phone-style train + valid), and vs PlantDoc (all of it: the app's field head was trained on PlantDoc).
2. Drops a photo if it is an exact or near copy (pHash <= 6 bits) of any of those, or a near copy of a photo
   already kept (duplicates inside / across sources).
3. Hard-links the kept photos to ~/UrbanAgriCare_local/realworld/field_test/<class>/ (no extra disk space) and writes
   field_test/manifest.csv, plus evaluation_results/v4_accuracy_check/field_manifest.csv and field_dropped.csv.
These photos are for testing only; they are never added to training.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from leak_check import near_matches  # noqa: E402

P = Path(__file__).resolve().parents[1]
RW = Path("~/UrbanAgriCare_local/realworld").expanduser()
SRC = RW / "field_sources"
OUT = RW / "field_test"
EVAL = P / "evaluation_results" / "v4_accuracy_check"
NEAR = 6


def main():
    rows = []
    for m in sorted(SRC.glob("*/manifest.csv")):
        if m.parent.name.startswith("plantdoc"):
            continue
        rows += list(csv.DictReader(open(m, encoding="utf-8")))
    rows = [r for r in rows if Path(r["path"]).exists()]
    srcs = sorted({Path(r["path"]).parents[1].name for r in rows})
    field_glob = ",".join(str(SRC / s) for s in srcs)
    ref = ["~/UrbanAgriCare_local/Datasets_v3/*/train", "~/UrbanAgriCare_local/Datasets_v3/*/valid",
           "~/UrbanAgriCare_local/realworld/phone_style/train", "~/UrbanAgriCare_local/realworld/phone_style/valid"]
    leak_json = EVAL / "leakage_field.json"
    subprocess.run([sys.executable, str(P / "Codes/leak_check.py"), "--out", str(leak_json), "--near", str(NEAR), "--ref", *ref,
                    "--set", f"field={field_glob}", "--set", f"plantdoc_all={SRC / 'plantdoc_train'},{SRC / 'plantdoc_test'}"], check=True)
    L = json.loads(leak_json.read_text())
    why = {}
    for p, q in L["sets"]["field"]["exact_pairs"]:
        why.setdefault(p, f"exact copy of training/validation photo {q}")
    for p, q, d in L["sets"]["field"]["near_pairs"]:
        why.setdefault(p, f"near copy (pHash distance {d}) of training/validation photo {q}")
    for p, q, d in L["between_sets"].get("field~plantdoc_all", {}).get("pairs", []):
        why.setdefault(p, f"near copy (pHash distance {d}) of PlantDoc photo {q} (the app's field head trained on PlantDoc)")

    cache = json.loads(Path("~/UrbanAgriCare_local/realworld/hash_cache.json").expanduser().read_text())
    kept, kept_h = [], []
    for r in rows:
        if r["path"] in why:
            continue
        md5, ph = cache[r["path"]]
        if ph is None:
            why[r["path"]] = "could not be read as an image"
            continue
        if kept_h:
            i, d = near_matches(np.array([ph], dtype=np.uint64), np.array(kept_h, dtype=np.uint64), NEAR)
            if d[0] <= NEAR:
                why[r["path"]] = f"near copy (pHash distance {int(d[0])}) of another collected photo {kept[i[0]]['path']}"
                continue
        kept.append(r)
        kept_h.append(ph)

    if OUT.exists():
        for f in OUT.rglob("*"):
            if f.is_file():
                f.unlink()  # only our own hard links; the originals stay in field_sources/
    out_rows = []
    for r in kept:
        src = Path(r["path"])
        dest = OUT / r["class"] / f"{r['source']}__{src.name}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dest)
        out_rows.append({**r, "path": str(dest), "original": r["path"]})
    fields = list(out_rows[0])
    for target in (OUT / "manifest.csv", EVAL / "field_manifest.csv"):
        with open(target, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in out_rows:
                w.writerow({**r, "path": r["path"].replace(str(Path.home()), "~"), "original": r["original"].replace(str(Path.home()), "~")}
                           if target.parent == EVAL else r)
    with open(EVAL / "field_dropped.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "source", "reason"])
        for r in rows:
            if r["path"] in why:
                w.writerow([r["path"].replace(str(Path.home()), "~"), r["class"], r["source"], why[r["path"]].replace(str(Path.home()), "~")])
    from collections import Counter
    c = Counter(r["class"] for r in out_rows)
    print(f"collected {len(rows)}, dropped {len(rows) - len(out_rows)}, kept {len(out_rows)} in {len(c)} classes")
    for k, v in sorted(c.items()):
        print(f"  {v:4d} {k}")


if __name__ == "__main__":
    main()
