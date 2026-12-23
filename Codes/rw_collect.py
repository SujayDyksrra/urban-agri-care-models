"""Collect REAL (not synthetic) labelled field photos for the final real-world test of the app's model.

Only for testing: these photos are never added to training. Every photo gets a manifest row with its source
page, licence, credit and the label evidence (the source's own class name). Sources are public datasets
published with a licence; each source's label is mapped to one of the app's 26 classes only where the
source states the same crop and disease.

    ~/UrbanAgriCare_local/collect-venv/bin/python Codes/rw_collect.py --source hf_rice_bd ... [--per-class 100]

Writes photos to ~/UrbanAgriCare_local/realworld/field_sources/<source>/<class>/ and rows to
~/UrbanAgriCare_local/realworld/field_sources/<source>/manifest.csv
"""
from __future__ import annotations

import argparse
import csv
import io
import random
import sys
from pathlib import Path

import requests

# This network's IPv6 route hangs (connections stall in SYN_SENT); curl falls back to IPv4 but Python does not.
import socket as _socket
import urllib3.util.connection as _u3c
_u3c.allowed_gai_family = lambda: _socket.AF_INET

sys.path.insert(0, str(Path(__file__).resolve().parent))

OUT = Path("~/UrbanAgriCare_local/realworld/field_sources").expanduser()
CACHE = OUT / "_cache"
UA = {"User-Agent": "urban-agri-care-eval/1.0 (research test set)"}

HF = "InriaXagriscienceFM"
SOURCES = {
    "hf_rice_bd": dict(
        kind="hf", repo=f"{HF}/rice_leaf_disease_bd_classification",
        source_page="https://zenodo.org/records/21140529", licence="CC BY 4.0",
        credit="Masud et al. 2026, IoT-RiceMobileNet, PLoS ONE doi:10.1371/journal.pone.0356383 (self-collected rice leaf images, Bangladesh)",
        labels=["bacterial_leaf_blight", "brown_spot", "healthy", "leaf_blast", "leaf_scald", "narrow_brown_spot"],
        mapping={"bacterial_leaf_blight": "Bacterial Leaf Blight", "brown_spot": "Brown Spot", "healthy": "Healthy Rice Leaf",
                 "leaf_blast": "Leaf Blast", "leaf_scald": "Leaf scald"}),
    "hf_chilli_chilcv": dict(
        kind="hf", repo=f"{HF}/chilli_pepper_chilli_leaf_curl_virus_chilcv_f_classification", max_shards=1,
        source_page="https://figshare.com/articles/dataset/Chilli_ChiLCV_Final_Ver_Dataset/32820110", licence="CC BY 4.0",
        credit="M, K. & Seethapathy, P. (2026) Chilli Leaf Curl Virus Dataset, figshare doi:10.6084/m9.figshare.32820110 (field photos, Coimbatore, India)",
        labels=["Healthy control", "Initial Symptoms of ChiLCV", "Severe Symptoms of ChiLCV"],
        mapping={"Healthy control": "Chilli___healthy", "Initial Symptoms of ChiLCV": "Chilli__Leaf_Curl_Virus",
                 "Severe Symptoms of ChiLCV": "Chilli__Leaf_Curl_Virus"}),
    "hf_potato_peru": dict(
        kind="hf", repo=f"{HF}/field_rgb_of_potato_leaves_classification",
        source_page="https://data.mendeley.com/datasets/kh8xjh2zyh", licence="CC BY 4.0",
        credit="Sanchez-Sanchez, Minguillo-Rubio & Arcila-Diaz (2026), field RGB potato leaves with late blight and healthy, Cajamarca, Peru",
        labels=["Health", "Phytophthora"],
        mapping={"Health": "Potato___healthy", "Phytophthora": "Potato___Late_blight"}),
    "hf_tomato_spidermite": dict(
        kind="hf", repo=f"{HF}/tomato_plant_spider_mite_damage_unlabeled",
        source_page="https://data.4tu.nl/datasets/2f504942-4d23-462f-a3a9-ded817017bbb/1", licence="CC0 1.0",
        credit="Nieuwenhuizen, Kool & Hemming (2019), Tomato plant spider mite damage images, 4TU doi:10.4121/uuid:a85de29f-ee38-4af4-a6c0-6107e42c5cef (Belgian greenhouse)",
        labels=["damaged", "healthy"],
        mapping={"damaged": "Tomato_Spider_mites_Two_spotted_spider_mite"}),
    "zen_paddy": dict(
        kind="zip", url="https://zenodo.org/api/records/15465369/files/PaddyDataset.zip/content",
        source_page="https://zenodo.org/records/15465369", licence="CC BY 4.0",
        credit="Paddy Disease w/ Non Rice Feature, Zenodo record 15465369 (sheath blight, rice blast, healthy rice field photos)",
        mapping={"DATASET/MODEL 2/HEALTHY/": "Healthy Rice Leaf", "DATASET/MODEL 2/RICE BLAST/": "Leaf Blast",
                 "DATASET/MODEL 2/SHEATH BLIGHT/": "Sheath Blight"}),
    "zen_chilli_cercospora": dict(
        kind="zip", url="https://zenodo.org/api/records/13272039/files/FINAL%20DATASET.zip/content",
        source_page="https://zenodo.org/records/13272039", licence="CC BY 4.0",
        credit="Cercospora Leaf Spot in Chili Pepper Leaves Image Dataset, Zenodo record 13272039",
        mapping={"DATASET_FINAL_FOLHAS/": "Chilli__Leaf_Spot"}),
    "zen_potato_tz": dict(
        kind="zip", url="https://zenodo.org/api/records/8286529/files/healthy.zip/content",
        source_page="https://zenodo.org/records/8286529", licence="CC BY 4.0",
        credit="Irish Potato Imagery Dataset (Mbeya, Tanzania; smartphone photos from smallholder farms), Zenodo record 8286529",
        mapping={"healthy/": "Potato___healthy"}),
    "zen_chilli_hawassa": dict(
        kind="zip", url="https://zenodo.org/api/records/17087046/files/CPSFR_healthy%20leaves.zip/content",
        source_page="https://zenodo.org/records/17087046", licence="CC BY 4.0",
        credit="Image dataset of healthy and pathogen-affected hot pepper (Capsicum frutescens) leaves, PLANTHEAD / EWA-BELT, Ethiopia, Zenodo record 17087046",
        mapping={"": "Chilli___healthy"}),
    "hf_tomato_westjava": dict(
        kind="hf_files", repo="tomatica/tomato-leaf-disease",
        folders=["gunungmanik_majalengka", "samarang_garut", "sanghiang_majalengka"],
        source_page="https://huggingface.co/datasets/tomatica/tomato-leaf-disease", licence="CC BY 4.0",
        credit="tomatica, Tomato Leaf Disease Dataset (field photos from three farming areas in West Java, Indonesia), Hugging Face",
        mapping={"bacterial_spot": "Tomato_Bacterial_spot", "early_blight": "Tomato_Early_blight", "healthy": "Tomato_healthy",
                 "late_blight": "Tomato_Late_blight", "mosaic_virus": "Tomato__Tomato_mosaic_virus",
                 "septoria_leaf_spot": "Tomato_Septoria_leaf_spot"}),
    "hf_tomato_abudhabi": dict(
        kind="hf", repo=f"{HF}/ad_greenhouse_tomato_leaf_diseas_classification", downscale=True,
        source_page="https://doi.org/10.6084/m9.figshare.31145998.v2", licence="CC BY 4.0",
        credit="Shafay, M. (2026) AD Dataset: 502-image greenhouse tomato leaf disease dataset, Abu Dhabi (Samsung S23 Ultra photos), figshare",
        labels=["Bacterial Spot", "Early Blight", "Healthy", "Mosaic Virus"],
        mapping={"Bacterial Spot": "Tomato_Bacterial_spot", "Early Blight": "Tomato_Early_blight", "Healthy": "Tomato_healthy",
                 "Mosaic Virus": "Tomato__Tomato_mosaic_virus"}),
    "hf_chilli_srilanka": dict(
        kind="hf_stream", repo="WaruniSHA/chilli-diseases",
        source_page="https://huggingface.co/datasets/WaruniSHA/chilli-diseases",
        licence="none stated (evaluation only; images not redistributed)",
        credit="WaruniSHA, chilli-diseases (Hugging Face, 2024; Sinhala/English class names, Sri Lanka); no licence or provenance published",
        labels=["Anthracnose", "Cercospora leaf spot Cercospora capsicib  (frog -eye)", "Chilli Leaf Curl Disease",
                "Powdery mildew - Leveillula taurica", "good", "naarati gana weema", "others", "warms"],
        mapping={"Anthracnose": "Chilli__Anthracnos"}),
    "plantwild": dict(
        kind="plantwild", repo="Voxel51/PlantWild",
        meta=str(OUT / "_cache/plantwild_meta/pw_samples.json"),
        source_page="https://huggingface.co/datasets/uqtwei2/PlantWild", licence="CC BY-NC-ND 4.0 (evaluation only; images not redistributed)",
        credit="Wei, Chen, Huang & Yu (2024) PlantWild, ACM MM 2024 (in-the-wild web photos, labels checked by agricultural experts); Voxel51 mirror",
        mapping={"bell pepper bacterial spot": "Pepper__bell___Bacterial_spot", "bell pepper leaf": "Pepper__bell___healthy",
                 "potato early blight": "Potato___Early_blight", "potato late blight": "Potato___Late_blight", "potato leaf": "Potato___healthy",
                 "rice blast": "Leaf Blast", "rice sheath blight": "Sheath Blight", "rice leaf": "Healthy Rice Leaf",
                 "tomato bacterial leaf spot": "Tomato_Bacterial_spot", "tomato early blight": "Tomato_Early_blight",
                 "tomato late blight": "Tomato_Late_blight", "tomato leaf": "Tomato_healthy", "tomato leaf mold": "Tomato_Leaf_Mold",
                 "tomato mosaic virus": "Tomato__Tomato_mosaic_virus", "tomato septoria leaf spot": "Tomato_Septoria_leaf_spot",
                 "tomato yellow leaf curl virus": "Tomato__Tomato_YellowLeaf__Curl_Virus"}),
    "hf_chilli_cold": dict(
        kind="hf", repo="Project-AgML/COLD_chili_leaf_disease_classification", shards=["raw/train-00000-of-00001.parquet"],
        source_page="https://data.mendeley.com/datasets/tf9dtfz9m6/2", licence="CC BY 4.0",
        credit="Dataset of chilli and onion plant leaf images (COLD), Karnataka, India; Data in Brief 2024 (PMC11170091); AgML mirror, raw split only",
        labels=["cercospora", "healthy", "mites_and_trips", "nutritional", "powdery mildew"],
        mapping={"cercospora": "Chilli__Leaf_Spot", "healthy": "Chilli___healthy"}),
    "plantdoc_train": dict(
        kind="folder", root=str(OUT / "_cache/PlantDoc-sparse/train"),
        source_page="https://github.com/pratikkayal/PlantDoc-Dataset", licence="CC BY 4.0",
        credit="Singh et al. (2020) PlantDoc: A Dataset for Visual Plant Disease Detection, CODS-COMAD (train split)",
        mapping={"Bell_pepper leaf spot": "Pepper__bell___Bacterial_spot", "Bell_pepper leaf": "Pepper__bell___healthy",
                 "Potato leaf early blight": "Potato___Early_blight", "Potato leaf late blight": "Potato___Late_blight",
                 "Tomato Early blight leaf": "Tomato_Early_blight", "Tomato Septoria leaf spot": "Tomato_Septoria_leaf_spot",
                 "Tomato leaf bacterial spot": "Tomato_Bacterial_spot", "Tomato leaf late blight": "Tomato_Late_blight",
                 "Tomato leaf mosaic virus": "Tomato__Tomato_mosaic_virus", "Tomato leaf yellow virus": "Tomato__Tomato_YellowLeaf__Curl_Virus",
                 "Tomato leaf": "Tomato_healthy", "Tomato mold leaf": "Tomato_Leaf_Mold",
                 "Tomato two spotted spider mites leaf": "Tomato_Spider_mites_Two_spotted_spider_mite"}),
    "plantdoc_test": dict(
        kind="folder", root=str(Path("~/UrbanAgriCare_local/realworld/plantdoc/test").expanduser()),
        source_page="https://github.com/pratikkayal/PlantDoc-Dataset", licence="CC BY 4.0",
        credit="Singh et al. (2020) PlantDoc: A Dataset for Visual Plant Disease Detection, CODS-COMAD (test split)",
        mapping=None),
}

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def collect_zip(name, cfg, per_class, seed):
    from remote_zip import open_remote_zip

    z = open_remote_zip(cfg["url"])
    by_cls = {}
    for n in z.namelist():
        if n.startswith("__MACOSX") or not n.lower().endswith(IMG_EXT):
            continue
        for prefix, cls in cfg["mapping"].items():
            if n.startswith(prefix):
                by_cls.setdefault(cls, []).append((n, prefix))
    manifest, taken = [], {}
    for cls, members in sorted(by_cls.items()):
        random.Random(seed).shuffle(members)
        for k, (n, prefix) in enumerate(members[:per_class]):
            dest = OUT / name / cls / f"{name}_{k:04d}{Path(n).suffix.lower()}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.write_bytes(z.read(n))
            manifest.append({"path": str(dest), "class": cls, "source": name, "source_page": cfg["source_page"],
                             "mirror": "", "source_item": n, "licence": cfg["licence"], "credit": cfg["credit"],
                             "label_evidence": f"source folder '{prefix.rstrip('/')}'"})
        taken[cls] = min(per_class, len(members))
    return manifest, taken


def collect_folder(name, cfg, per_class, seed):
    import shutil

    root = Path(cfg["root"])
    manifest, taken = [], {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        cls = folder.name if cfg["mapping"] is None else cfg["mapping"].get(folder.name)
        if cls is None:
            continue
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT)
        random.Random(seed).shuffle(files)
        for k, f in enumerate(files[:per_class]):
            dest = OUT / name / cls / f"{name}_{k:04d}{f.suffix.lower()}"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            manifest.append({"path": str(dest), "class": cls, "source": name, "source_page": cfg["source_page"],
                             "mirror": "", "source_item": f"{folder.name}/{f.name}", "licence": cfg["licence"],
                             "credit": cfg["credit"], "label_evidence": f"source folder '{folder.name}'"})
        taken[cls] = taken.get(cls, 0) + min(per_class, len(files))
    return manifest, taken


def save_small(data, dest, max_side=1600):
    """Save a copy no larger than max_side px on the long side (the disk is nearly full; phones send smaller anyway)."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        if max(im.size) > max_side:
            im.thumbnail((max_side, max_side))
        dest = dest.with_suffix(".jpg")
        im.save(dest, quality=90)
    return dest


def collect_hf_files(name, cfg, per_class, seed):
    by_cls = {}
    for top in cfg["folders"]:
        for sub in requests.get(f"https://huggingface.co/api/datasets/{cfg['repo']}/tree/main/{top}", headers=UA, timeout=60).json():
            label = sub["path"].split("/")[-1]
            if sub["type"] != "directory" or label not in cfg["mapping"]:
                continue
            files = requests.get(f"https://huggingface.co/api/datasets/{cfg['repo']}/tree/main/{sub['path']}", headers=UA, timeout=60).json()
            by_cls.setdefault(cfg["mapping"][label], []).extend(
                (f["path"], label) for f in files if f["type"] == "file" and f["path"].lower().endswith(IMG_EXT))
    manifest, taken = [], {}
    for cls, items in sorted(by_cls.items()):
        items.sort()
        random.Random(seed).shuffle(items)
        sel = items[:per_class]
        ok = fetch_many([(f"https://huggingface.co/datasets/{cfg['repo']}/resolve/main/{path}",
                          (OUT / name / cls / f"{name}_{k:04d}.jpg")) for k, (path, label) in enumerate(sel)])
        for k, (path, label) in enumerate(sel):
            dest = OUT / name / cls / f"{name}_{k:04d}.jpg"
            if dest not in ok:
                continue
            manifest.append({"path": str(dest), "class": cls, "source": name, "source_page": cfg["source_page"], "mirror": "",
                             "source_item": path, "licence": cfg["licence"], "credit": cfg["credit"],
                             "label_evidence": f"source folder '{label}' ({path.split('/')[0]})"})
        taken[cls] = sum(1 for m in manifest if m["class"] == cls)
        print(f"  {name} {cls}: {taken[cls]}", flush=True)
    return manifest, taken


def collect_hf_stream(name, cfg, per_class, seed):
    """Like collect_hf, but one shard at a time, keeping only mapped rows and removing each shard afterwards."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    keep = [i for i, l in enumerate(cfg["labels"]) if l in cfg["mapping"]]
    rows = []
    for shard in hf_shards(cfg["repo"]):
        local = download(f"https://huggingface.co/datasets/{cfg['repo']}/resolve/main/{shard}", CACHE / cfg["repo"] / shard)
        t = pq.read_table(local)
        idx = [i for i, v in enumerate(t.column("label").to_pylist()) if v in keep]
        import pyarrow as pa

        imgs = t.column("image").take(pa.array(idx, pa.int64())).to_pylist() if idx else []
        for i, img in zip(idx, imgs):
            src = cfg["labels"][t.column("label")[i].as_py()]
            rows.append({"img": img, "src_label": src, "cls": cfg["mapping"][src], "src_id": f"{shard}#{i}"})
        del t
        local.unlink()
    random.Random(seed).shuffle(rows)
    taken, manifest = {}, []
    for r in rows:
        n = taken.get(r["cls"], 0)
        if n >= per_class:
            continue
        dest = OUT / name / r["cls"] / f"{name}_{n:04d}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            dest = save_small(r["img"]["bytes"], dest)
        except Exception:
            continue
        taken[r["cls"]] = n + 1
        manifest.append({"path": str(dest), "class": r["cls"], "source": name, "source_page": cfg["source_page"], "mirror": "",
                         "source_item": r["src_id"], "licence": cfg["licence"], "credit": cfg["credit"],
                         "label_evidence": f"source class '{r['src_label']}' in a chilli disease dataset"})
    return manifest, taken


def fetch_many(jobs, workers=8):
    """jobs: list of (url, dest). Downloads missing ones in parallel; returns the set of dests that exist afterwards."""
    from concurrent.futures import ThreadPoolExecutor

    def one(job):
        url, dest = job
        if dest.exists():
            return dest
        try:
            r = requests.get(url, headers=UA, timeout=(15, 90))
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            return save_small(r.content, dest)
        except Exception:
            return None

    with ThreadPoolExecutor(workers) as ex:
        return {d for d in ex.map(one, jobs) if d}


def collect_plantwild(name, cfg, per_class, seed):
    import json

    samples = json.loads(Path(cfg["meta"]).read_text())["samples"]
    by_cls = {}
    for s in samples:
        lab = s["ground_truth"]["label"]
        if lab in cfg["mapping"]:
            by_cls.setdefault(cfg["mapping"][lab], []).append(s)
    manifest, taken = [], {}
    for cls, items in sorted(by_cls.items()):
        items.sort(key=lambda s: s["filepath"])
        random.Random(seed).shuffle(items)
        items = items[: per_class + 15]
        dest_of = lambda s: OUT / name / cls / (name + "_" + s["filepath"].replace("data/", "").replace("/", "_").rsplit(".", 1)[0] + ".jpg")  # noqa: E731
        ok = fetch_many([(f"https://huggingface.co/datasets/{cfg['repo']}/resolve/main/{s['filepath']}", dest_of(s)) for s in items])
        k = 0
        for s in items:
            if k >= per_class or dest_of(s) not in ok:
                continue
            manifest.append({"path": str(dest_of(s)), "class": cls, "source": name,
                             "source_page": s.get("source_url") or cfg["source_page"], "mirror": f"https://huggingface.co/datasets/{cfg['repo']}",
                             "source_item": f"{s['filepath']} ({s['dataset_version']}, {s.get('split')})", "licence": cfg["licence"],
                             "credit": cfg["credit"], "label_evidence": f"PlantWild class '{s['ground_truth']['label']}'"})
            k += 1
        taken[cls] = k
        print(f"  {name} {cls}: {k}", flush=True)
    return manifest, taken


def hf_shards(repo):
    r = requests.get(f"https://huggingface.co/api/datasets/{repo}/tree/main/data", headers=UA, timeout=60)
    r.raise_for_status()
    return sorted(f["path"] for f in r.json() if f["path"].endswith(".parquet"))


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with requests.get(url, headers=UA, stream=True, timeout=(15, 120)) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    return dest


def collect_hf(name, cfg, per_class, seed):
    import pyarrow.parquet as pq
    from PIL import Image

    rows = []
    for shard in (cfg.get("shards") or hf_shards(cfg["repo"]))[: cfg.get("max_shards")]:
        local = download(f"https://huggingface.co/datasets/{cfg['repo']}/resolve/main/{shard}", CACHE / cfg["repo"] / shard)
        t = pq.read_table(local)
        cols = t.column_names
        for i, (img, lab) in enumerate(zip(t.column("image").to_pylist(), t.column("label").to_pylist())):
            src_label = cfg["labels"][lab]
            if src_label in cfg["mapping"]:
                rows.append({"img": img, "src_label": src_label, "cls": cfg["mapping"][src_label],
                             "src_id": f"{shard}#{i}" + (f" split={t.column('split')[i]}" if "split" in cols else "")})
    rng = random.Random(seed)
    rng.shuffle(rows)
    taken, manifest = {}, []
    for r in rows:
        if taken.get(r["cls"], 0) >= per_class:
            continue
        data = r["img"]["bytes"]
        try:
            with Image.open(io.BytesIO(data)) as im:
                im.verify()
        except Exception:
            continue
        orig = Path(r["img"].get("path") or "img.jpg")
        n = taken.get(r["cls"], 0)
        dest = OUT / name / r["cls"] / f"{name}_{n:04d}{orig.suffix.lower() or '.jpg'}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if cfg.get("downscale"):
            dest = save_small(data, dest)
        else:
            dest.write_bytes(data)
        taken[r["cls"]] = n + 1
        manifest.append({"path": str(dest), "class": r["cls"], "source": name, "source_page": cfg["source_page"],
                         "mirror": f"https://huggingface.co/datasets/{cfg['repo']}", "source_item": f"{r['src_id']} ({orig.name})",
                         "licence": cfg["licence"], "credit": cfg["credit"], "label_evidence": f"source class '{r['src_label']}'"})
    return manifest, taken


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", nargs="+", required=True, choices=sorted(SOURCES))
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    for name in a.source:
        cfg = SOURCES[name]
        fn = {"hf": collect_hf, "zip": collect_zip, "folder": collect_folder, "hf_files": collect_hf_files, "hf_stream": collect_hf_stream, "plantwild": collect_plantwild}[cfg["kind"]]
        manifest, taken = fn(name, cfg, a.per_class, a.seed)
        with open(OUT / name / "manifest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest[0]))
            w.writeheader()
            w.writerows(manifest)
        print(f"{name}: {len(manifest)} photos {taken}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
