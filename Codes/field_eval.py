"""Scores from field_score.py outputs, in the ways the app can answer:

  alone      : disease model, one view, all 26 classes (top-1 / top-3)
  alone_tta  : mean of the 3 views, all 26 classes
  plant      : plant given (only that crop's classes compete), 3-view mean  (= app known-crop without a head)
  plant_head : plant given + field head (tomato / potato / bell pepper only; the app's field_head.npz rule,
               weight 0.7); other crops same as 'plant'

    python Codes/field_eval.py --npz evaluation_results/v4_accuracy_check/features/field_test.npz \
        --head <field_head.npz> --model-file <disease_classifier.tflite> --out <json>

The ranking code mirrors backend/field_head.py (read, not imported, so the frontend repo is never touched).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FIELD_WEIGHT = 0.7
TO_TREAT = None  # model class -> crop name used by the head ("Tomato", "Potato", "Pepper,_bell", "Chilli", "Rice")


def crop_of(name):
    if name.startswith("Pepper__bell"):
        return "Pepper,_bell"
    for c in ("Chilli", "Potato", "Tomato"):
        if name.startswith(c):
            return c
    return "Rice"


def treat_label(name):
    """Model class name -> the treatments.json label the head files use (as backend MODEL_TO_TREATMENT_LABEL)."""
    m = {"Pepper__bell___Bacterial_spot": "Pepper,_bell___Bacterial_spot", "Pepper__bell___healthy": "Pepper,_bell___healthy",
         "Tomato_Bacterial_spot": "Tomato___Bacterial_spot", "Tomato_Early_blight": "Tomato___Early_blight",
         "Tomato_Late_blight": "Tomato___Late_blight", "Tomato_Leaf_Mold": "Tomato___Leaf_Mold",
         "Tomato_Septoria_leaf_spot": "Tomato___Septoria_leaf_spot",
         "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato___Spider_mites Two-spotted_spider_mite",
         "Tomato__Target_Spot": "Tomato___Target_Spot", "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
         "Tomato__Tomato_mosaic_virus": "Tomato___Tomato_mosaic_virus", "Tomato_healthy": "Tomato___healthy"}
    return m.get(name, name)


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def load_heads(path, model_file):
    if not path or not Path(path).exists():
        return {}
    heads = {}
    with np.load(path) as d:
        if model_file and str(d["model_id"]) != hashlib.sha256(Path(model_file).read_bytes()).hexdigest():
            raise SystemExit(f"{path} was trained for another disease model")
        for crop in ("Pepper,_bell", "Potato", "Tomato", "Chilli", "Rice"):
            if f"{crop}|w" in d:
                heads[crop] = (d[f"{crop}|w"], d[f"{crop}|b"], [str(x) for x in d[f"{crop}|labels"]])
    return heads


def rank_plant(probs, feats, names, crop, head):
    """Mirror of field_head.rank for one known crop. Returns class indices, best first."""
    keep = np.array([crop_of(n) == crop for n in names])
    mean = probs.astype(np.float64).mean(axis=0)
    mass = float(mean[keep].sum())
    scores = np.where(keep, mean, 0.0) / max(mass, 1e-9)
    if head is not None:
        w, b, labels = head
        f = feats.astype(np.float64)
        f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
        field = softmax(f @ w.T + b).mean(axis=0)
        scores = scores * (1 - FIELD_WEIGHT)
        tl = [treat_label(n) for n in names]
        for lab, p in zip(labels, field):
            scores[tl.index(lab)] += FIELD_WEIGHT * float(p)
    order = [i for i in np.argsort(scores)[::-1] if keep[i]]
    return order


def rank_plant_nohead(probs, names, crop):
    return rank_plant(probs, None, names, crop, None)


def evaluate(npz, heads, subset=None):
    d = np.load(npz, allow_pickle=False)
    sel = np.arange(len(d["classes"])) if subset is None else np.array([i for i, p in enumerate(d["paths"]) if str(p) in subset])
    P, F = d["probs"][sel], d["feats"][sel]
    names = [str(x) for x in d["names"]]
    idx = {n: i for i, n in enumerate(names)}
    y = np.array([idx[str(c)] for c in d["classes"][sel]])
    sources = [str(s) for s in d["sources"][sel]]
    res = defaultdict(lambda: defaultdict(list))  # method -> class -> list of (top1, top3)
    per_row = {"alone": [], "plant": [], "plant_head": []}
    for i in range(len(y)):
        cls = names[y[i]]
        crop = crop_of(cls)
        o1 = np.argsort(P[i, 0])[::-1]
        ot = np.argsort(P[i].mean(0))[::-1]
        op = rank_plant(P[i], F[i], names, crop, None)
        oh = rank_plant(P[i], F[i], names, crop, heads.get(crop)) if heads.get(crop) is not None else rank_plant_nohead(P[i], names, crop)
        for m, o in (("alone", o1), ("alone_tta", ot), ("plant", op), ("plant_head", oh)):
            res[m][cls].append((o[0] == y[i], y[i] in list(o[:3])))
        per_row["alone"].append(names[o1[0]])
        per_row["plant"].append(names[op[0]])
        per_row["plant_head"].append(names[oh[0]])
    out = {"n": int(len(y)), "methods": {}, "per_class": {}, "by_source": {}, "by_crop": {}}
    for m, by in res.items():
        allr = [x for v in by.values() for x in v]
        present = [c for c in names if by.get(c)]
        out["methods"][m] = {"top1": float(np.mean([a for a, _ in allr])), "top3": float(np.mean([b for _, b in allr])),
                             "macro_top1": float(np.mean([np.mean([a for a, _ in by[c]]) for c in present]))}
        for c in present:
            out["per_class"].setdefault(c, {"n": len(by[c])})[m] = float(np.mean([a for a, _ in by[c]]))
            out["per_class"][c][m + "_top3"] = float(np.mean([b for _, b in by[c]]))
    for m in ("alone", "plant", "plant_head"):
        pr = per_row[m]
        for key, grp in (("by_source", sources), ("by_crop", [crop_of(names[v]) for v in y])):
            acc = defaultdict(list)
            for g, pred, t in zip(grp, pr, y):
                acc[g].append(pred == names[t])
            for g, v in acc.items():
                out[key].setdefault(g, {"n": len(v)})[m] = float(np.mean(v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--head", default=None)
    ap.add_argument("--model-file", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset", default=None, help="CSV with a path column: score only these photos")
    ap.add_argument("--head-crops", default="Pepper,_bell;Tomato", help="crops that use the head (app: tomato + pepper)")
    a = ap.parse_args()
    import csv

    heads = {k: v for k, v in load_heads(a.head, a.model_file).items() if k in a.head_crops.split(";")}
    subset = {r["path"] for r in csv.DictReader(open(a.subset))} if a.subset else None
    r = evaluate(a.npz, heads, subset)
    Path(a.out).write_text(json.dumps(r, indent=1))
    for m, v in r["methods"].items():
        print(f"{m:11s} top-1 {100 * v['top1']:5.1f}%  top-3 {100 * v['top3']:5.1f}%  macro {100 * v['macro_top1']:5.1f}%")
    for g, v in sorted(r["by_crop"].items()):
        print(f"  {g:13s} n={v['n']:5d} alone {100 * v['alone']:5.1f}  plant {100 * v['plant']:5.1f}  plant+head {100 * v['plant_head']:5.1f}")


if __name__ == "__main__":
    main()
