"""Score the app's model (v4 = run 2) on a photo set, two ways, from a read-only copy of the backend:

  model alone   the 26-class disease model's own top-3 (no gate, no checks)
  app pipeline  services.diagnose_image(): gate -> open-set check -> confidence / answer-policy threshold,
                exactly the backend's code. Outcome per photo: answer (label), plantnet_gate, plantnet_openset
                (the app would ask Pl@ntNet), not_leaf, retake.
                Not included: main.py's Pl@ntNet crop cross-check (needs the Pl@ntNet key), see report.

    <backend>/.venv/bin/python Codes/v4_check.py --backend <copy of backend/> --name clean_test \
        --root ~/UrbanAgriCare_local/Datasets_v3/*/test --out evaluation_results/v4_accuracy_check/preds

--root takes folders with one sub-folder per model class; --manifest takes a CSV with columns path,class
(other columns are kept, e.g. source_url, license).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--root", nargs="*", default=[])
ap.add_argument("--manifest", default=None)
ap.add_argument("--out", required=True)
args = ap.parse_args()
sys.path.insert(0, str(Path(args.backend).expanduser()))
import classifier as C  # noqa: E402
import numpy as np  # noqa: E402
import services  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
state = C._load_models()
names = state["disease_names"]
items = []
for pattern in args.root:
    for root in sorted(glob.glob(str(Path(pattern).expanduser()))):
        for cls in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            items += [{"path": str(p), "class": cls.name} for p in sorted(cls.rglob("*")) if p.suffix.lower() in EXTS]
if args.manifest:
    with open(args.manifest, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            items.append(dict(row))
unknown = sorted({i["class"] for i in items} - set(names))
if unknown:
    sys.exit(f"Classes not in the model: {unknown}")

out = []
t0 = time.time()
for k, it in enumerate(items):
    data = Path(it["path"]).read_bytes()
    try:
        probs, _ = state["disease_model"].run(C._preprocess(data))
        top = np.argsort(probs)[::-1][:3]
        it["top3"] = [names[i] for i in top]
        it["top3_conf"] = [round(float(probs[i]), 4) for i in top]
    except C.LowQualityImageError:
        it["top3"], it["top3_conf"] = [], []
    try:
        d = services.diagnose_image(data)
        inv = {v: k2 for k2, v in C.MODEL_TO_TREATMENT_LABEL.items()}
        it["app"], it["app_label"], it["app_conf"] = "answer", inv.get(d["label"], d["label"]), d["confidence"]
    except C.UnsupportedLeafError:
        g = state["gate_model"](C._preprocess(data))
        thr = float(state["decision"]["gate"]["threshold_not_supported"])
        it["app"] = "plantnet_gate" if 1.0 - float(g[state["gate_names"].index("supported_leaf")]) >= thr else "plantnet_openset"
    except C.NotSureError:
        it["app"] = "retake"
    except C.LowQualityImageError as e:
        it["app"] = "not_leaf" if str(e) == C.NOT_A_LEAF_MESSAGE else "retake"
    out.append(it)
    if (k + 1) % 500 == 0:
        print(f"{args.name}: {k + 1}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
Path(args.out).mkdir(parents=True, exist_ok=True)
(Path(args.out) / f"{args.name}.json").write_text(json.dumps(out))
acc = np.mean([i["top3"][:1] == [i["class"]] for i in out])
print(f"{args.name}: {len(out)} photos, model-alone top-1 {acc:.2%}, done in {time.time() - t0:.0f}s")
