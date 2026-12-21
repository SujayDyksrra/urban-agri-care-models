"""Where do photos go in the app? Runs the backend's own services.diagnose_image() (what /diagnose calls) on sets of photos with a given
model folder and counts each route:

  answer        a disease answer (right or wrong label counted for supported leaves)
  plantnet      "a leaf, but not one we diagnose" -> the app asks Pl@ntNet to name the plant
                (split into: turned away by the gate / by the open-set check)
  not_leaf      "this doesn't look like a leaf"
  retake        not sure -> retake with tips

    AGRI_MODELS_DIR=<backend models folder> python Codes/gate_route_test.py --backend ~/Desktop/urban-agri-care-frontend/backend \
        --out result.json

Photo sets: clean test leaves (Datasets_v3/*/test), phone-style test leaves (realworld/phone_style/test),
other plants never trained on (other_leaves_heldout + the gate's test other-plant photos) and objects from the
gate's test split (models/runs/gate_20261214-0855_test_lists.json, written by train_gate_realworld.py
--write-test-lists).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--backend", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--lists", default=str(Path(__file__).resolve().parents[1] / "models/runs/gate_20261214-0855_test_lists.json"))
args = ap.parse_args()
sys.path.insert(0, str(Path(args.backend).expanduser()))
import classifier as C  # noqa: E402
import services  # noqa: E402

L = Path("~/UrbanAgriCare_local").expanduser()
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
lists = json.loads(Path(args.lists).read_text())


def imgs(folder):
    return sorted(str(p) for p in Path(folder).rglob("*") if p.suffix.lower() in EXTS)


def labelled(pattern_dirs):
    out = []
    for d in pattern_dirs:
        for cls in sorted(x for x in Path(d).iterdir() if x.is_dir()):
            out += [(p, cls.name) for p in imgs(cls)]
    return out


sets = {
    "supported_clean": labelled(sorted(L.glob("Datasets_v3/*/test"))),
    "supported_phone_style": labelled([L / "realworld/phone_style/test"]),
    "other_plants": [(p, None) for p in imgs(L / "other_leaves_heldout") + lists["other_plant_leaf"]],
    "objects": [(p, None) for p in lists["not_leaf"]],
}
state = C._load_models()
gnames = state["gate_names"]
thr = float(state["decision"]["gate"]["threshold_not_supported"])
print(f"models: {C.MODELS_DIR}  gate threshold {thr}", flush=True)
result = {"models_dir": str(C.MODELS_DIR), "gate_threshold": thr, "sets": {}}
for name, items in sets.items():
    c = Counter()
    for path, cls in items:
        data = Path(path).read_bytes()
        try:
            d = services.diagnose_image(data)
            if cls is None:
                c["answer"] += 1
            else:
                c["answer_right" if d["label"] == C.MODEL_TO_TREATMENT_LABEL.get(cls) else "answer_wrong"] += 1
        except C.UnsupportedLeafError:
            g = state["gate_model"](C._preprocess(data))
            c["plantnet_by_gate" if 1.0 - float(g[gnames.index("supported_leaf")]) >= thr else "plantnet_by_openset"] += 1
        except C.NotSureError:
            c["retake"] += 1
        except C.LowQualityImageError as e:
            c["not_leaf" if str(e) == C.NOT_A_LEAF_MESSAGE else "retake"] += 1
    n = len(items)
    result["sets"][name] = {"photos": n, **{k: v / n for k, v in sorted(c.items())}}
    print(name, n, {k: f"{v / n:.2%}" for k, v in sorted(c.items())}, flush=True)
Path(args.out).write_text(json.dumps(result, indent=2))
