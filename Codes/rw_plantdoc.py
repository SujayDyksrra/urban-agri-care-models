"""Real-world test photos from PlantDoc (Singh et al. 2020, CC BY 4.0), mapped to our class names.

    python Codes/rw_plantdoc.py --repo <cloned PlantDoc-Dataset folder> --out ~/UrbanAgriCare_local/realworld/plantdoc

Only PlantDoc's test split is used (as a real-world test set; nothing here is trained on).
PlantDoc covers our tomato, potato and bell pepper classes; chilli and rice aren't in it.
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agri_common as ac  # noqa: E402

# (words that must all appear in PlantDoc's folder name, lower case) -> our class
RULES = [
    (("bell", "pepper", "spot"), "Pepper__bell___Bacterial_spot"),
    (("bell", "pepper"), "Pepper__bell___healthy"),
    (("potato", "early"), "Potato___Early_blight"),
    (("potato", "late"), "Potato___Late_blight"),
    (("tomato", "early"), "Tomato_Early_blight"),
    (("tomato", "septoria"), "Tomato_Septoria_leaf_spot"),
    (("tomato", "bacterial"), "Tomato_Bacterial_spot"),
    (("tomato", "late"), "Tomato_Late_blight"),
    (("tomato", "mosaic"), "Tomato__Tomato_mosaic_virus"),
    (("tomato", "yellow"), "Tomato__Tomato_YellowLeaf__Curl_Virus"),
    (("tomato", "mold"), "Tomato_Leaf_Mold"),
    (("tomato", "spider"), "Tomato_Spider_mites_Two_spotted_spider_mite"),
]
HEALTHY_EXACT = {"tomato leaf": "Tomato_healthy", "potato leaf": "Potato___healthy"}

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
src, out = Path(a.repo).expanduser() / "test", Path(a.out).expanduser() / "test"
for folder in sorted(p for p in src.iterdir() if p.is_dir()):
    key = re.sub(r"\s+", " ", folder.name.lower().replace("_", " ")).strip()
    cls = HEALTHY_EXACT.get(key) or next((c for words, c in RULES if all(w in key for w in words)), None)
    if cls is None:
        print(f"not one of our classes: {folder.name}")
        continue
    files = [p for p in folder.iterdir() if ac.is_image(p)]
    (out / cls).mkdir(parents=True, exist_ok=True)
    for p in files:
        shutil.copy2(p, out / cls / p.name)
    print(f"{folder.name:40s} -> {cls:45s} {len(files)}")
print("READY")
