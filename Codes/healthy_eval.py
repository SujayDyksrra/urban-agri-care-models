"""Healthy vs diseased errors per crop, from field_score.py outputs.

    .venv/bin/python Codes/healthy_eval.py --npz features/field_test.npz [--subset balanced_50_v2.csv] --out healthy_<tag>.json

For each crop: healthy leaves called diseased, and diseased leaves called healthy, for
  alone : the model's own top-1 over all 26 classes (one view; "diseased" = any non-healthy class, any crop)
  plant : plant given, 3-view mean, only that crop's classes compete
plus the threshold trade-off (plant given): answer "diseased" only if the best disease's probability is at least
(1 + margin) x the healthy probability; otherwise answer healthy.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from field_eval import crop_of  # noqa: E402

MARGINS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--subset", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = np.load(a.npz)
    names = [str(x) for x in d["names"]]
    sel = np.arange(len(d["classes"]))
    if a.subset:
        keep = {r["path"] for r in csv.DictReader(open(a.subset))}
        sel = np.array([i for i, p in enumerate(d["paths"]) if str(p) in keep])
    P = d["probs"][sel].astype(np.float64)
    y = [str(c) for c in d["classes"][sel]]
    healthy_idx = {crop_of(n): i for i, n in enumerate(names) if "healthy" in n.lower()}
    out = {}
    for crop in sorted(healthy_idx):
        rows = [i for i, c in enumerate(y) if crop_of(c) == crop]
        if not rows:
            continue
        cls_idx = [j for j, n in enumerate(names) if crop_of(n) == crop]
        hi = healthy_idx[crop]
        is_h = np.array(["healthy" in y[i].lower() for i in rows])
        one = P[rows, 0]
        alone_pred = one.argmax(1)
        alone_says_h = np.isin(alone_pred, list(healthy_idx.values()))
        mean = P[rows].mean(1)[:, cls_idx]
        hpos = cls_idx.index(hi)
        dis = np.delete(mean, hpos, axis=1)
        r = {"healthy_photos": int(is_h.sum()), "diseased_photos": int((~is_h).sum()),
             "alone": {"healthy_called_diseased": float(np.mean(~alone_says_h[is_h])) if is_h.any() else None,
                       "diseased_called_healthy": float(np.mean(alone_says_h[~is_h])) if (~is_h).any() else None}}
        for m in MARGINS:
            says_d = dis.max(1) >= (1 + m) * mean[:, hpos]
            r[f"plant_margin_{m}"] = {"healthy_called_diseased": float(np.mean(says_d[is_h])) if is_h.any() else None,
                                      "diseased_called_healthy": float(np.mean(~says_d[~is_h])) if (~is_h).any() else None}
        r["plant"] = r["plant_margin_0.0"]
        out[crop] = r
    Path(a.out).write_text(json.dumps(out, indent=1))
    for crop, r in out.items():
        line = f"{crop:13s} healthy {r['healthy_photos']:4d} diseased {r['diseased_photos']:4d} | alone H->D {pc(r['alone']['healthy_called_diseased'])} D->H {pc(r['alone']['diseased_called_healthy'])} |"
        for m in MARGINS:
            v = r[f"plant_margin_{m}"]
            line += f" m{m}: {pc(v['healthy_called_diseased'])}/{pc(v['diseased_called_healthy'])}"
        print(line)


def pc(x):
    return "  -  " if x is None else f"{100 * x:4.1f}%"


if __name__ == "__main__":
    main()
