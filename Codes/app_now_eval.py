"""The app as it is now (v4 + plant first + field add-on), recomputed from saved model outputs.

    python Codes/app_now_eval.py --app-copy <folder with copies of the app's field_head.py, field_head.npz and classifier.py as classifier_copy.py>
        --model-file <the app's disease_classifier.tflite (read only, for the fingerprint)>

For each saved set (features/<set>.npz: 3 views of probabilities and 1280 features per photo, from the app's v4 tflite)
it scores, with the plant known:
  model alone : the 3 views averaged, only that plant's classes compared (no add-on)
  app         : the app's own field_head.rank() on the same numbers (disease layers for tomato, potato, pepper;
                healthy layer; field-photo layer)
Nothing in the app folder is changed: field_head.py is imported from the copy, with a stand-in `classifier` module.
Writes evaluation_results/v4_accuracy_check/features/app_now_eval.json.
"""
import argparse
import json
import sys
import types
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from field_eval import crop_of  # noqa: E402

E = Path("evaluation_results/v4_accuracy_check")
F = E / "features"
# Sources the add-on was trained on (backend/tools/train_field_head.py, EXTRA_SOURCES + HEALTHY_SOURCES).
ADDON_TRAIN = {"zen_potato_tz", "hf_potato_peru", "hf_chilli_chilcv", "hf_chilli_cold", "zen_chilli_cercospora", "zen_chilli_hawassa",
               "hf_rice_bd", "zen_paddy", "hf_tomato_abudhabi", "hf_tomato_spidermite", "hf_tomato_westjava"}

ap = argparse.ArgumentParser()
ap.add_argument("--app-copy", required=True)
ap.add_argument("--model-file", required=True)
a = ap.parse_args()

stub = types.ModuleType("classifier")
stub.MODELS_DIR = Path(a.app_copy)
stub.DISEASE_MODEL_FILE = Path(a.model_file)
sys.modules["classifier"] = stub
sys.path.insert(0, a.app_copy)
import field_head  # noqa: E402
import ast  # noqa: E402

# The app's own model-class -> treatments.json label map, read (not imported) from a copy of its classifier.py.
_tree = ast.parse(Path(a.app_copy, "classifier_copy.py").read_text())
TREAT = next(ast.literal_eval(n.value) for n in _tree.body if isinstance(n, ast.Assign)
             and getattr(n.targets[0], "id", "") == "MODEL_TO_TREATMENT_LABEL")


def treat_label(name):
    return TREAT[name]

assert field_head._load().get("Tomato") is not None, "field_head.npz does not fit this model file"


def score(name, keep=None):
    d = np.load(F / f"{name}.npz", allow_pickle=True)
    names = [str(x) for x in d["names"]]
    labels = [treat_label(x) for x in names]
    probs, feats, classes, sources = d["probs"], d["feats"].astype(np.float32), d["classes"], d["sources"]
    res = defaultdict(lambda: {"n": 0, "alone": 0, "app": 0})
    for i in range(len(classes)):
        if keep is not None and not keep(str(sources[i])):
            continue
        true = str(classes[i])
        crop = crop_of(true)
        tlabel = treat_label(true)
        crop_t = tlabel.split("___", 1)[0]
        m = probs[i].mean(axis=0)
        mask = np.array([crop_of(x) == crop for x in names])
        alone = names[int(np.argmax(np.where(mask, m, -1)))]
        app = field_head.rank(probs[i], feats[i], labels, [crop_t])[0][0]
        healthy = true.endswith("healthy") or true == "Healthy Rice Leaf"
        for key in (("all",), ("crop", crop), ("class", true), ("kind", "healthy" if healthy else "diseased"),
                    ("crop_kind", crop, "healthy" if healthy else "diseased")):
            r = res["|".join(key)]
            r["n"] += 1
            r["alone"] += alone == true
            r["app"] += app == tlabel
            if key == ("kind", "diseased"):
                r.setdefault("alone_called_healthy", 0)
                r.setdefault("app_called_healthy", 0)
                r["alone_called_healthy"] += alone.endswith("healthy") or alone == "Healthy Rice Leaf"
                r["app_called_healthy"] += app.endswith("healthy")
    out = {k: {**v, "alone_pct": round(100 * v["alone"] / v["n"], 2), "app_pct": round(100 * v["app"] / v["n"], 2)} for k, v in res.items()}
    cls = [v for k, v in out.items() if k.startswith("class|")]
    out["balanced"] = {"alone_pct": round(float(np.mean([v["alone_pct"] for v in cls])), 2),
                       "app_pct": round(float(np.mean([v["app_pct"] for v in cls])), 2)}
    return out


result = {"app_field_head_md5": __import__("hashlib").md5(Path(a.app_copy, "field_head.py").read_bytes()).hexdigest(),
          "field_head_npz_md5": __import__("hashlib").md5(Path(a.app_copy, "field_head.npz").read_bytes()).hexdigest(),
          "addon_training_sources": sorted(ADDON_TRAIN),
          "sets": {"clean_test": score("clean_test"), "phone_style_test": score("phone_style_test"),
                   "field_test": score("field_test"),
                   "field_test_addon_unseen": score("field_test", keep=lambda s: s not in ADDON_TRAIN)}}
(F / "app_now_eval.json").write_text(json.dumps(result, indent=1))
for s, r in result["sets"].items():
    h, dz = r["kind|healthy"], r["kind|diseased"]
    print(f"{s:26} n={r['all']['n']:5}  right {r['all']['alone_pct']:5.1f} -> {r['all']['app_pct']:5.1f}  balanced {r['balanced']['alone_pct']:5.1f} -> "
          f"{r['balanced']['app_pct']:5.1f}  healthy right {h['alone_pct']:5.1f} -> {h['app_pct']:5.1f}  diseased right {dz['alone_pct']:5.1f} -> "
          f"{dz['app_pct']:5.1f}  diseased called healthy {100 * dz['alone_called_healthy'] / dz['n']:4.1f}% -> {100 * dz['app_called_healthy'] / dz['n']:4.1f}%")
    print("   " + "  ".join(f"{k.split('|')[1]} {v['alone_pct']:.1f}->{v['app_pct']:.1f} (n={v['n']})" for k, v in r.items() if k.startswith("crop|")))
