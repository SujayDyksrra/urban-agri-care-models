"""Classify one or more leaf photos, the same way the app's backend does.

    python Codes/predict.py path/to/leaf.jpg
    python Codes/predict.py photos/*.jpg --model models/runs/<run>/disease_classifier.tflite

Default model: the newest models/runs/disease_*/disease_classifier.tflite, or
K-Hai's models/urban_agri_care_finetuned.keras if there is no run yet.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import agri_common as ac
import model_io


def newest_model(task):
    runs = sorted((ac.MODELS_DIR / "runs").glob(f"{task}_*/{ac.BACKEND_FILES[task][0]}"),
                  key=lambda p: p.stat().st_mtime)
    if runs:
        return runs[-1]
    return ac.MODELS_DIR / ("urban_agri_care_finetuned.keras" if task == "disease" else "crop_classifier.keras")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("images", nargs="+")
ap.add_argument("--task", choices=["disease", "crop"], default="disease")
ap.add_argument("--model", default=None)
ap.add_argument("--names", default=None)
ap.add_argument("--top", type=int, default=3)
args = ap.parse_args()

model_path = Path(args.model) if args.model else newest_model(args.task)
from evaluate import _names_for  # noqa: E402

names = _names_for(model_path, args.task, args.names)
predictor = model_io.Predictor(model_path)
print(f"Model: {model_path} ({predictor.kind})\n")
for img in args.images:
    probs = predictor(ac.scale_pixels(ac.load_image_pil(img))[None])[0]
    print(img)
    for i in np.argsort(-probs)[: args.top]:
        extra = ""
        if args.task == "disease":
            extra = "  (healthy)" if ac.is_healthy(names[i]) else "  (diseased)"
        print(f"  {probs[i]:6.1%}  {names[i]}{extra}")
    print()
