"""Bangladesh smartphone chilli leaves (Mendeley wzc6r6w5w5 v3, CC BY 4.0), via the AgML Hugging Face mirror.

    ~/UrbanAgriCare_local/collect-venv/bin/python Codes/rw_bdchilli.py

Downloads one parquet shard at a time, saves every photo (long side 1600 px) to
~/UrbanAgriCare_local/realworld/field_sources/mendeley_bd_chilli/<class>/ and deletes the shard.
The manifest records each photo's EXIF capture date and phone model, used later to split test and training by
capture day (photos from one day / one phone never end up on both sides).
"""
from __future__ import annotations

import csv
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rw_collect as R  # noqa: E402  (forces IPv4)

NAME = "mendeley_bd_chilli"
REPO = "InriaXagriscienceFM/chilli_pepper_chili_leaf_disease_annotated_sma_unlabeled"
LABELS = ["Anthracnose", "Cercospora Leaf Spot", "Fresh Leaf", "Leaf Curl Disease"]
MAP = {"Anthracnose": "Chilli__Anthracnos", "Cercospora Leaf Spot": "Chilli__Leaf_Spot",
       "Fresh Leaf": "Chilli___healthy", "Leaf Curl Disease": "Chilli__Leaf_Curl_Virus"}
PAGE = "https://data.mendeley.com/datasets/wzc6r6w5w5/3"
CREDIT = ("Chili Leaf Disease Dataset: Annotated Smartphone Images of Anthracnose, Cercospora Leaf Spot, Leaf Curl Disease, "
          "and Healthy Leaves in Bangladesh, Mendeley Data wzc6r6w5w5 v3 (via AgML mirror " + REPO + ")")


def exif_info(data):
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769) if ex else {}
            date = (sub.get(36867) or ex.get(306) or "")
            return str(date)[:10].replace(":", "-"), str(ex.get(272, "")).strip()
    except Exception:
        return "", ""


def main():
    import pyarrow.parquet as pq

    out = R.OUT / NAME
    rows, n = [], 0
    for shard in R.hf_shards(REPO):
        local = R.download(f"https://huggingface.co/datasets/{REPO}/resolve/main/{shard}", R.CACHE / REPO / shard)
        pf = pq.ParquetFile(local)
        for batch in pf.iter_batches(batch_size=16, columns=["image", "label"]):
            for img, lab in zip(batch.column("image").to_pylist(), batch.column("label").to_pylist()):
                src = LABELS[lab]
                cls = MAP[src]
                date, model = exif_info(img["bytes"])
                dest = out / cls / f"{NAME}_{n:04d}.jpg"
                dest.parent.mkdir(parents=True, exist_ok=True)
                R.save_small(img["bytes"], dest)
                rows.append({"path": str(dest), "class": cls, "source": NAME, "source_page": PAGE, "mirror": f"https://huggingface.co/datasets/{REPO}",
                             "source_item": f"{shard}#{n}", "licence": "CC BY 4.0", "credit": CREDIT,
                             "label_evidence": f"source class '{src}' (labelled by the dataset authors); captured {date or '?'} on {model or '?'}"})
                n += 1
        del pf
        local.unlink()
        print(f"{shard}: {n} photos so far", flush=True)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter

    print(Counter(r["class"] for r in rows))
    print(Counter(r["label_evidence"].split("captured ")[1] for r in rows).most_common(40))


if __name__ == "__main__":
    main()
