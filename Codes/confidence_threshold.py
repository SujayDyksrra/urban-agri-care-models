"""Pick a "not sure, retake the photo" confidence threshold for a model, on the VALIDATION photos.

    python Codes/confidence_threshold.py models/runs/<run>/disease_classifier.tflite --target 0.97

Finds the lowest top-1 confidence at which the predictions at or above it are
at least --target correct (e.g. 97%), and how many validation photos would fall
below it (the app would answer "Not sure, retake the photo" for those).
Uses the backend's own image code. The test photos are not used.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import agri_common as ac
import model_io

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("model")
ap.add_argument("--task", choices=["disease", "crop"], default="disease")
ap.add_argument("--data", default=str(ac.DEFAULT_DATA_DIR))
ap.add_argument("--target", type=float, default=0.97, help="wanted accuracy above the threshold")
args = ap.parse_args()

model_path = Path(args.model)
data_dir = Path(args.data).expanduser()
names_file = model_path.parent / ac.BACKEND_FILES[args.task][1]
model_names = json.loads(names_file.read_text()) if names_file.exists() else ac.class_names_for(args.task, data_dir)
truth_names = ac.class_names_for(args.task, data_dir)
files = ac.list_split(data_dir, "valid", args.task)
pred = model_io.Predictor(model_path)

conf, correct = [], []
for i in range(0, len(files.paths), 32):
    batch = np.stack([ac.scale_pixels(ac.load_image_pil(p)) for p in files.paths[i:i + 32]])
    probs = pred(batch)
    for j, pr in enumerate(probs):
        conf.append(float(pr.max()))
        correct.append(model_names[int(pr.argmax())] == truth_names[files.labels[i + j]])
conf, correct = np.array(conf), np.array(correct)

lines = [f"Model: {model_path}", f"Validation photos: {len(conf)}, overall accuracy {correct.mean():.2%}", "",
         f"{'threshold':>9s} {'acc above':>9s} {'share below (not sure)':>23s}"]
best = None
for t in np.round(np.arange(0.0, 1.0, 0.05), 2):
    above = conf >= t
    acc = correct[above].mean() if above.any() else 1.0
    lines.append(f"{t:9.2f} {acc:9.2%} {1 - above.mean():23.2%}")
for t in np.round(np.arange(0.0, 1.0, 0.01), 2):
    above = conf >= t
    if above.any() and correct[above].mean() >= args.target:
        best = (t, correct[above].mean(), 1 - above.mean())
        break
lines.append("")
if best:
    lines.append(f"Suggested threshold: {best[0]:.2f}: predictions at or above it are {best[1]:.2%} correct; "
                 f"{best[2]:.2%} of validation photos fall below it (\"Not sure, retake the photo\").")
else:
    lines.append(f"No threshold reaches {args.target:.0%} accuracy.")
report = "\n".join(lines)
print(report)
(model_path.parent / "confidence_threshold.txt").write_text(report + "\n", encoding="utf-8")
