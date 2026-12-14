"""Shared settings and data loading for the Urban Agri-Care leaf models.

Every training, evaluation and export script imports this file, so the class
order, the crop mapping and the photo preprocessing live in exactly one place.

The backend (urban-agri-care-frontend/backend/classifier.py) expects:
  * input  : float32 [1, 224, 224, 3], RGB, pixels scaled to -1..1 (x / 127.5 - 1)
  * output : softmax over 29 disease classes in models/class_names.json order,
             or over 5 crops in models/crop_names.json order
  * files  : disease_classifier.tflite + disease_class_names.json,
             crop_classifier.tflite + crop_names.json
The model itself contains no rescaling layer: the backend scales the pixels.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT / "Datasets"
MODELS_DIR = PROJECT / "models"

# The three dataset folders inside Datasets/, each with train/ valid/ test/.
DATASET_FOLDERS = ("Chilli_Cleaned", "Rice_Cleaned_Complete", "PlantVillage_Cleaned")
SPLITS = ("train", "valid", "test")

IMAGE_SIZE = (224, 224)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}

# Files the backend loads (see the module docstring).
BACKEND_FILES = {
    "disease": ("disease_classifier.tflite", "disease_class_names.json"),
    "crop": ("crop_classifier.tflite", "crop_names.json"),
}
CROP_NAMES = ["Chilli", "Pepper", "Potato", "Rice", "Tomato"]

# The 29 classes the backend knows how to map to treatments, in model order.
# Kept here as well as in models/class_names.json so a renamed dataset folder
# is caught before hours of training, not after deployment.
DISEASE_NAMES = [
    "Bacterial Leaf Blight", "Brown Spot", "Chilli __Whitefly", "Chilli __Yellowish",
    "Chilli__Anthracnos", "Chilli__Damping_Off", "Chilli__Leaf_Curl_Virus",
    "Chilli__Leaf_Spot", "Chilli__Veinal_Mottle_Virus", "Chilli___healthy",
    "Healthy Rice Leaf", "Leaf Blast", "Leaf scald", "Pepper__bell___Bacterial_spot",
    "Pepper__bell___healthy", "Potato___Early_blight", "Potato___Late_blight",
    "Potato___healthy", "Sheath Blight", "Tomato_Bacterial_spot", "Tomato_Early_blight",
    "Tomato_Late_blight", "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato__Tomato_mosaic_virus", "Tomato_healthy",
]
HEALTHY_CLASSES = {"Chilli___healthy", "Healthy Rice Leaf", "Pepper__bell___healthy",
                   "Potato___healthy", "Tomato_healthy"}

# Paths listed in this file (one per line, relative to Datasets/) are skipped.
# check_dataset.py writes it; nothing is ever deleted.
EXCLUDE_FILE_NAME = "bad_images.txt"

# Classes listed in this file (one name per line, in Datasets/) are left out of
# training and evaluation: the model then predicts only the remaining classes.
# prepare_datasets.py --drop "<class>" writes it. The backend accepts any subset
# of the 29 names, as long as the .tflite and its names file come from one run.
DROPPED_FILE_NAME = "dropped_classes.txt"


def crop_of(dataset_folder: str, class_name: str) -> str:
    """Crop of a disease class, from its dataset folder and class name."""
    if dataset_folder == "Chilli_Cleaned":
        return "Chilli"
    if dataset_folder == "Rice_Cleaned_Complete":
        return "Rice"
    for prefix in ("Pepper", "Potato", "Tomato"):
        if class_name.startswith(prefix):
            return prefix
    raise ValueError(f"Can't tell the crop of {dataset_folder}/{class_name}")


def crop_of_class(class_name: str) -> str:
    """Crop of one of the 29 disease classes, from its name alone."""
    if class_name.startswith("Chilli"):
        return "Chilli"
    for prefix in ("Pepper", "Potato", "Tomato"):
        if class_name.startswith(prefix):
            return prefix
    return "Rice"


def is_healthy(class_name: str) -> bool:
    return class_name in HEALTHY_CLASSES


def read_dropped(data_dir: Path | None = None) -> set[str]:
    """Disease classes listed in <data_dir>/dropped_classes.txt (empty if there is no such file)."""
    f = Path(data_dir or DEFAULT_DATA_DIR) / DROPPED_FILE_NAME
    if not f.exists():
        return set()
    names = {l.strip() for l in f.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.strip().startswith("#")}
    unknown = sorted(names - set(DISEASE_NAMES))
    if unknown:
        raise SystemExit(f"{f} lists classes that aren't among the 29: {unknown}")
    return names


def class_names_for(task: str, data_dir: Path | None = None) -> list[str]:
    """Class order of the model: the 29 disease classes minus any dropped ones, or the 5 crops."""
    if task != "disease":
        return list(CROP_NAMES)
    dropped = read_dropped(data_dir)
    return [n for n in DISEASE_NAMES if n not in dropped]


@dataclass
class Split:
    paths: list[str] = field(default_factory=list)
    labels: list[int] = field(default_factory=list)       # index into class_names
    sources: list[str] = field(default_factory=list)      # dataset folder of each photo
    disease: list[str] = field(default_factory=list)      # disease class of each photo


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS and not path.name.startswith(".")


def read_excludes(data_dir: Path) -> set[str]:
    f = data_dir / EXCLUDE_FILE_NAME
    if not f.exists():
        return set()
    lines = (l.strip() for l in f.read_text(encoding="utf-8").splitlines())
    return {str((data_dir / l).resolve()) for l in lines if l and not l.startswith("#")}


def dataset_classes(data_dir: Path) -> dict[str, list[str]]:
    """Class folders of each dataset (from train/), after checking the layout.

    Folders of dropped classes (dropped_classes.txt) are ignored, and need not exist.
    """
    dropped = read_dropped(data_dir)
    problems = []
    found = {}
    for name in DATASET_FOLDERS:
        root = data_dir / name
        if not root.is_dir():
            problems.append(f"missing folder {root}")
            continue
        per_split = {}
        for split in SPLITS:
            if not (root / split).is_dir():
                problems.append(f"missing folder {root / split}")
                continue
            per_split[split] = sorted(p.name for p in (root / split).iterdir()
                                      if p.is_dir() and not p.name.startswith(".") and p.name not in dropped)
        if "train" in per_split:
            found[name] = per_split["train"]
            for split, classes in per_split.items():
                if classes != per_split["train"]:
                    diff = sorted(set(classes) ^ set(per_split["train"]))
                    problems.append(f"{name}/{split} has different class folders from train: {diff}")
    if problems:
        raise SystemExit("Dataset layout problems:\n  - " + "\n  - ".join(problems)
                         + f"\nExpected {data_dir}/<{'|'.join(DATASET_FOLDERS)}>/<train|valid|test>/<class>/")

    all_classes = [c for cs in found.values() for c in cs]
    dupes = sorted({c for c in all_classes if all_classes.count(c) > 1})
    missing = sorted(set(DISEASE_NAMES) - set(all_classes) - dropped)
    extra = sorted(set(all_classes) - set(DISEASE_NAMES))
    msgs = []
    if dupes:
        msgs.append(f"class folders used by two datasets: {dupes}")
    if missing:
        msgs.append(f"classes the app expects but the dataset lacks: {missing}")
    if extra:
        msgs.append(f"class folders the app doesn't know (rename them to one of the 29 names): {extra}")
    if msgs:
        raise SystemExit("Class folders don't match the 29 classes the backend uses"
                         + (f" (minus the {len(dropped)} dropped ones)" if dropped else "") + ":\n  - "
                         + "\n  - ".join(msgs))
    return found


def list_split(data_dir: Path, split: str, task: str) -> Split:
    """All photos of one split with their labels, in a stable order."""
    classes = dataset_classes(data_dir)
    names = class_names_for(task, data_dir)
    index = {n: i for i, n in enumerate(names)}
    skip = read_excludes(data_dir)
    out = Split()
    for ds_name, ds_classes in classes.items():
        for c in ds_classes:
            label = index[c] if task == "disease" else index[crop_of(ds_name, c)]
            for p in sorted((data_dir / ds_name / split / c).rglob("*")):
                if is_image(p) and str(p.resolve()) not in skip:
                    out.paths.append(str(p))
                    out.labels.append(label)
                    out.sources.append(ds_name)
                    out.disease.append(c)
    return out


# --------------------------------------------------------------------------
# Preprocessing. Two implementations that give the same pixels:
#   * load_image_pil: exactly the backend's code (PIL, EXIF rotation, bilinear)
#   * tf_load_image : a TensorFlow version for fast training pipelines
# --------------------------------------------------------------------------

def load_image_pil(path_or_bytes) -> "np.ndarray":
    """224x224x3 float32 in 0..255, prepared exactly like the backend does."""
    import io
    import numpy as np
    from PIL import Image, ImageOps

    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else Path(path_or_bytes).read_bytes()
    with Image.open(io.BytesIO(data)) as image:
        image = ImageOps.exif_transpose(image)
        rgb = image.convert("RGB").resize(IMAGE_SIZE, Image.BILINEAR)
    return np.asarray(rgb, dtype=np.float32)


def scale_pixels(x):
    """0..255 -> -1..1, identical to mobilenet_v2.preprocess_input and the backend."""
    return x / 127.5 - 1.0


def tf_load_image(path):
    """TensorFlow version of load_image_pil (without EXIF rotation): 0..255 float32.

    antialias=True makes the downscale match PIL's bilinear filter. K-Hai's
    scripts used image_dataset_from_directory, which resizes without
    antialiasing, so the model saw slightly different (sharper, more aliased)
    pixels in training than the backend gives it.
    """
    import tensorflow as tf

    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMAGE_SIZE, method="bilinear", antialias=True)
    img = tf.clip_by_value(img, 0.0, 255.0)
    img.set_shape((*IMAGE_SIZE, 3))
    return img


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def limit_split(s: Split, limit_per_class: int, seed: int = 42) -> Split:
    """Random subset with at most `limit_per_class` photos per disease class (0 = all)."""
    if not limit_per_class:
        return s
    import random
    from collections import Counter

    order = list(range(len(s.paths)))
    random.Random(seed).shuffle(order)
    seen, keep = Counter(), []
    for i in order:
        if seen[s.disease[i]] < limit_per_class:
            seen[s.disease[i]] += 1
            keep.append(i)
    keep.sort()
    return Split([s.paths[i] for i in keep], [s.labels[i] for i in keep],
                 [s.sources[i] for i in keep], [s.disease[i] for i in keep])


def list_folder(folder: Path, task: str, data_dir: Path | None = None) -> Split:
    """Photos in <folder>/<class name>/ for any subset of the classes (e.g. your own phone photos).

    Sub-folders can be named with one of the 29 disease classes or, for the
    crop task, also with a crop name. Unknown folder names stop with an error;
    folders of dropped classes are skipped with a note.
    """
    names = class_names_for(task, data_dir)
    dropped = read_dropped(data_dir)
    index = {n: i for i, n in enumerate(names)}
    out = Split()
    unknown = []
    for sub in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        c = sub.name
        if task == "disease" and c in dropped:
            print(f"Skipping {sub}: {c} is a dropped class")
            continue
        if task == "crop" and c in DISEASE_NAMES:
            label = index[crop_of_class(c)]
        elif c in index:
            label = index[c]
        else:
            unknown.append(c)
            continue
        for p in sorted(sub.rglob("*")):
            if is_image(p):
                out.paths.append(str(p))
                out.labels.append(label)
                out.sources.append(Path(folder).name)
                out.disease.append(c)
    if unknown:
        raise SystemExit(f"Unknown class folders in {folder}: {unknown}. Use names from "
                         f"models/class_names.json{' or crop names' if task == 'crop' else ''}.")
    return out
