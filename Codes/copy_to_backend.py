"""Copy a trained model into the app's backend, keeping a backup of the old one.

    python Codes/copy_to_backend.py models/runs/disease_20261214-0930
    python Codes/copy_to_backend.py models/runs/crop_20261214-1200 --backend ~/Desktop/urban-agri-care-frontend/backend

It copies <task>_classifier.tflite and its class-names file into
backend/models/, after copying the current ones to backend/models_backup/<date-time>/.
Nothing is deleted. Check the new model with evaluate.py before you run this.
"""
import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import agri_common as ac

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run_dir", help="a folder in models/runs/")
ap.add_argument("--backend", default=str(Path.home() / "Desktop" / "urban-agri-care-frontend" / "backend"))
args = ap.parse_args()

run, backend = Path(args.run_dir), Path(args.backend).expanduser()
meta_file = run / "metadata.json"
if not meta_file.exists():
    raise SystemExit(f"{run} is not a training run folder (no metadata.json).")
meta = json.loads(meta_file.read_text(encoding="utf-8"))
task = meta["task"]
files = ac.BACKEND_FILES[task]
if not (backend / "classifier.py").exists():
    raise SystemExit(f"No backend at {backend}. Pass --backend <path to the backend folder>.")
names = json.loads((run / files[1]).read_text(encoding="utf-8"))
if task == "crop":
    ok = names == ac.CROP_NAMES
else:  # any subset of the 29, in the same relative order (e.g. with some classes dropped)
    ok = (len(names) == len(set(names)) and set(names) <= set(ac.DISEASE_NAMES)
          and names == [n for n in ac.DISEASE_NAMES if n in set(names)])
if not ok:
    raise SystemExit("The run's class names aren't ones the backend maps (or not in its order); not copying.")
left_out = [n for n in ac.DISEASE_NAMES if n not in names] if task == "disease" else []
if left_out:
    print(f"This model leaves out {len(left_out)} classes: {', '.join(left_out)}")

dst = backend / "models"
backup = backend / "models_backup" / datetime.now().strftime("%Y%m%d-%H%M%S")
backup.mkdir(parents=True, exist_ok=True)
for f in files:
    if (dst / f).exists():
        shutil.copy2(dst / f, backup / f)
    shutil.copy2(run / f, dst / f)
print(f"Copied {', '.join(files)} into {dst}")
print(f"Old files backed up in {backup}")
print(f"Test accuracy of this model: {meta['test']['accuracy']:.1%}")
print("Next: bump MODEL_VERSION in backend/classifier.py, try it locally, then commit and push "
      "(don't commit models_backup/).")
