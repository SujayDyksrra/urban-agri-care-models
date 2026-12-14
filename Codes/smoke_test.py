"""Check that the whole pipeline works, before (or without) the real photos.

    python Codes/smoke_test.py            # about 3-5 minutes on a laptop
    python Codes/smoke_test.py --offline  # skips downloading the ImageNet weights

It makes a small stand-in dataset of coloured pattern images with the real
folder layout and all 29 class names (in a temporary folder, not in Datasets/),
then runs prepare_datasets.py, check_dataset.py, a short train.py, evaluate.py, predict.py and
export_tflite.py on it. Accuracy on these fake images means nothing; the test
only proves every step runs and the exported files have the backend's format.
Nothing in Datasets/ or models/ is touched.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import agri_common as ac

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--offline", action="store_true", help="random weights instead of ImageNet (no download)")
ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
args = ap.parse_args()

codes = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp(prefix="agri_smoke_"))
data = tmp / "Datasets"
rng = np.random.default_rng(0)


def fake_image(class_idx, size):
    """A pattern whose colour and stripes depend on the class, plus noise."""
    h, w = size
    hue = np.array([(class_idx * 37) % 255, (class_idx * 91) % 255, (class_idx * 151) % 255], float)
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = (np.sin((xx + yy * (class_idx % 5)) / (3 + class_idx % 7)) + 1) / 2
    img = hue * (0.5 + 0.5 * stripes[..., None]) + rng.normal(0, 20, (h, w, 3))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


classes = {"Chilli_Cleaned": [c for c in ac.DISEASE_NAMES if c.startswith("Chilli")],
           "PlantVillage_Cleaned": [c for c in ac.DISEASE_NAMES if c.startswith(("Pepper", "Potato", "Tomato"))]}
classes["Rice_Cleaned_Complete"] = [c for c in ac.DISEASE_NAMES
                                    if c not in classes["Chilli_Cleaned"] + classes["PlantVillage_Cleaned"]]
formats = [("jpg", "JPEG", "RGB"), ("png", "PNG", "RGBA"), ("jpeg", "JPEG", "L"), ("bmp", "BMP", "RGB"),
           ("webp", "WEBP", "RGB")]

# A stand-in for the raw downloads, with the same quirks as the real ones:
# chilli already split but with rotated/flipped copies across splits, rice with
# aug_* copies, PlantVillage with a nested duplicate copy and a 0-byte file.
raw = tmp / "RAW"


def save(img, folder, name, k):
    ext, fmt, mode = formats[k % len(formats)]
    folder.mkdir(parents=True, exist_ok=True)
    img.convert(mode).save(folder / f"{name}.{ext}", fmt)
    return folder / f"{name}.{ext}"


for k, c in enumerate(ac.DISEASE_NAMES):
    for i in range(12):
        img = fake_image(k, (int(rng.integers(180, 400)), int(rng.integers(180, 400))))
        if c in classes["Chilli_Cleaned"]:
            base = raw / "Chilli Plant Diseases Dataset"
            save(img, base / "train" / c, f"leaf{i}", k + i)
            save(img.rotate(90, expand=True), base / ("test" if i % 3 == 0 else "train") / c,
                 f"ROTATE90-leaf{i}", k + i)
            save(img.transpose(Image.FLIP_TOP_BOTTOM), base / ("valid" if i % 3 == 1 else "train") / c,
                 f"FLIPV-leaf{i}", k + i)
        elif c in classes["Rice_Cleaned_Complete"]:
            save(img, raw / "Rice_Leaf_AUG" / c, f"IMG_{i}", k + i)
            save(img.rotate(180), raw / "Rice_Leaf_AUG" / c, f"aug_{i}_0", k + i)
        else:
            p = save(img, raw / "archive" / "PlantVillage" / c, f"pv_{i}", k + i)
            (raw / "archive" / "PlantVillage" / "PlantVillage" / c).mkdir(parents=True, exist_ok=True)
            (raw / "archive" / "PlantVillage" / "PlantVillage" / c / p.name).write_bytes(p.read_bytes())
(raw / "archive" / "PlantVillage" / "Tomato__Tomato_YellowLeaf__Curl_Virus" / "svn-r6Yb5c").write_bytes(b"")
# extra/ photos (like the Mendeley downloads): 6 new ones each for a PlantVillage and a rice
# class, one copy of a photo that's already in the raw data, and one big photo to shrink
for c in ("Potato___healthy", "Leaf Blast"):
    k = ac.DISEASE_NAMES.index(c)
    for i in range(6):
        save(fake_image(k, (int(rng.integers(180, 400)), int(rng.integers(180, 400)))),
             raw / "extra" / c, f"mendeley_{i}", k + i)
dup_src = sorted((raw / "archive" / "PlantVillage" / "Potato___healthy").iterdir())[0]
(raw / "extra" / "Potato___healthy" / f"copy_of_{dup_src.name}").write_bytes(dup_src.read_bytes())
fake_image(ac.DISEASE_NAMES.index("Leaf Blast"), (900, 1200)).save(raw / "extra" / "Leaf Blast" / "big.png")

steps = []


def run(name, cmd):
    print(f"\n### {name}\n$ {' '.join(map(str, cmd))}", flush=True)
    r = subprocess.run([sys.executable, *map(str, cmd)])
    steps.append((name, r.returncode == 0))
    if r.returncode:
        print(f"!!! {name} failed")
    return r.returncode == 0


run("prepare_datasets from the raw downloads", [codes / "prepare_datasets.py", "--raw", raw, "--out", data])
leak = False
import csv  # noqa: E402
rows = list(csv.DictReader(open(data / "split_manifest.csv", encoding="utf-8")))
by_group = {}
for r_ in rows:
    by_group.setdefault((r_["dataset"], r_["class"], r_["group"]), set()).add(r_["split"])
leak = any(len(v) > 1 for v in by_group.values())
steps.append(("no photo group is in two splits", not leak and bool(rows)))
steps.append(("rice aug copies left out", not any("aug_" in r_["source"] for r_ in rows)))
steps.append(("nested PlantVillage copy ignored", not any("PlantVillage/PlantVillage" in r_["source"] for r_ in rows)))
extra_rows = [r_ for r_ in rows if "/extra/" in r_["source"]]
steps.append(("extra photos added to the right datasets, the copy left out",
              len(extra_rows) == 13
              and {(r_["dataset"], r_["class"]) for r_ in extra_rows}
              == {("PlantVillage_Cleaned", "Potato___healthy"), ("Rice_Cleaned_Complete", "Leaf Blast")}
              and not any("copy_of_" in r_["source"] for r_ in extra_rows)
              and {r_["split"] for r_ in extra_rows} == {"train", "valid", "test"}))
readme = (data / "README.md").read_text(encoding="utf-8") if (data / "README.md").exists() else ""
steps.append(("Datasets/README.md and manifest list classes, sources and licenses",
              "Potato___healthy" in readme and "Sources and licenses" in readme
              and all(r_["license"] for r_ in rows)
              and all("PlantVillage" in r_["source_dataset"] for r_ in rows if "/archive/PlantVillage/" in r_["source"])))
big = next(r_ for r_ in rows if r_["source"].endswith("big.png"))
with Image.open(data / big["destination"]) as im_:
    steps.append(("big photos shrunk to 384 px JPEGs", max(im_.size) == 384 and im_.format == "JPEG"))
# one broken file and one test photo that is a copy of a training photo
(data / "Rice_Cleaned_Complete" / "train" / "Brown Spot" / "broken.jpg").write_bytes(b"not an image")
src = data / "Rice_Cleaned_Complete" / "train" / "Leaf Blast"
dup = next(p for p in sorted(src.iterdir()) if p.suffix == ".jpg")
(data / "Rice_Cleaned_Complete" / "test" / "Leaf Blast" / "copy.jpg").write_bytes(dup.read_bytes())
print(f"Stand-in dataset: {data}")

run("check_dataset --full", [codes / "check_dataset.py", "--data", data, "--full",
                             "--report", tmp / "dataset_check.txt", "--min-per-class", "1"])
excl = (data / ac.EXCLUDE_FILE_NAME).read_text() if (data / ac.EXCLUDE_FILE_NAME).exists() else ""
steps.append(("broken photo and test duplicate were excluded",
              "broken.jpg" in excl and "copy.jpg" in excl))

w = ["--weights", "none"] if args.offline else []
for task in ("disease", "crop"):
    out = tmp / f"run_{task}"
    if not run(f"train --task {task}", [codes / "train.py", "--task", task, "--data", data, "--out", out,
                                        "--quick", "--batch", "16", *w]):
        continue
    tfl, names = ac.BACKEND_FILES[task]
    ok = (out / tfl).exists() and json.loads((out / names).read_text()) == ac.class_names_for(task, data)
    steps.append((f"{task}: backend files present with the right class order", ok))
    run(f"evaluate --task {task}", [codes / "evaluate.py", "--task", task, "--data", data,
                                    "--model", out / tfl, "--model", out / f"{task}_classifier.keras",
                                    "--out", tmp / "eval"])
    sample = next((data / "PlantVillage_Cleaned" / "test" / "Tomato_healthy").iterdir())
    run(f"predict --task {task}", [codes / "predict.py", "--task", task, "--model", out / tfl, sample])

# A dataset with one class dropped: prepare, check, train, and install into a stand-in backend
drop = "Chilli__Damping_Off"
data2 = tmp / "Datasets_dropped"
if run("prepare_datasets --drop", [codes / "prepare_datasets.py", "--raw", raw, "--out", data2, "--drop", drop]):
    steps.append(("dropped class not copied and listed in dropped_classes.txt",
                  not any((data2 / "Chilli_Cleaned" / sp / drop).exists() for sp in ac.SPLITS)
                  and ac.read_dropped(data2) == {drop}))
    run("check_dataset with a dropped class", [codes / "check_dataset.py", "--data", data2,
                                               "--report", tmp / "dataset_check2.txt", "--min-per-class", "1"])
    out2 = tmp / "run_dropped"
    if run("train --task disease with a dropped class",
           [codes / "train.py", "--task", "disease", "--data", data2, "--out", out2, "--quick", "--batch", "16", *w]):
        names2 = json.loads((out2 / "disease_class_names.json").read_text())
        steps.append(("dropped-class model has 28 classes in backend order",
                      len(names2) == 28 and drop not in names2
                      and names2 == [n for n in ac.DISEASE_NAMES if n != drop]))
        backend = tmp / "backend"
        (backend / "models").mkdir(parents=True)
        (backend / "classifier.py").write_text("# stand-in\n")
        (backend / "models" / "disease_classifier.tflite").write_bytes(b"old")
        if run("copy_to_backend with a 28-class model", [codes / "copy_to_backend.py", out2, "--backend", backend]):
            steps.append(("backend got the 28-class files and a backup of the old ones",
                          json.loads((backend / "models" / "disease_class_names.json").read_text()) == names2
                          and any(p.name == "disease_classifier.tflite"
                                  for p in (backend / "models_backup").rglob("*"))))

old = ac.MODELS_DIR / "urban_agri_care_finetuned.keras"
if old.exists():
    run("export_tflite on K-Hai's model", [codes / "export_tflite.py", old, tmp / "old_model.tflite"])

print("\n" + "=" * 60)
for name, ok in steps:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}")
failed = [n for n, ok in steps if not ok]
print("=" * 60)
print("All steps passed: the code is ready for the real Datasets folder." if not failed
      else f"{len(failed)} step(s) failed; see the output above.")
if args.keep:
    print(f"Files kept in {tmp}")
else:
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
sys.exit(1 if failed else 0)
