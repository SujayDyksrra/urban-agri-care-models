"""Picture gallery of a model's answers on the test photos.

    python Codes/test_gallery.py models/runs/<disease run> [--out evaluation_results/morning_report]

Writes:
  gallery_<crop>.png        a few correctly classified test photos per class (green border)
  wrong_predictions_N.png   the misclassified test photos (red border), sorted by class, 50 per page
  gallery.html              every test photo with its true label, prediction, top-3 and a
                            correct/wrong mark; a checkbox shows only the wrong ones.
                            The photos are linked from the Datasets folder, not copied.
Uses the run's .tflite with the backend's own image code.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import agri_common as ac
import model_io

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("run_dir")
ap.add_argument("--data", default=str(ac.DEFAULT_DATA_DIR))
ap.add_argument("--out", default=str(ac.PROJECT / "evaluation_results" / "morning_report"))
ap.add_argument("--per-class", type=int, default=4, help="correct examples per class in the crop galleries")
ap.add_argument("--max-wrong", type=int, default=100)
ap.add_argument("--suffix", default="", help="added to every output name, e.g. _v3 -> gallery_v3.html")
ap.add_argument("--backend", default=None,
                help="the app's backend folder: also show what the app answers (answered / not sure / turned away)")
args = ap.parse_args()

run, out = Path(args.run_dir), Path(args.out)
out.mkdir(parents=True, exist_ok=True)
data_dir = Path(args.data).expanduser()
names = json.loads((run / "disease_class_names.json").read_text())
truth_names = ac.class_names_for("disease", data_dir)
files = ac.list_split(data_dir, "test", "disease")
pred = model_io.Predictor(run / "disease_classifier.tflite")

rows = []
for i in range(0, len(files.paths), 32):
    batch = files.paths[i:i + 32]
    probs = pred(np.stack([ac.scale_pixels(ac.load_image_pil(p)) for p in batch]))
    for j, pr in enumerate(probs):
        top = np.argsort(-pr)[:3]
        rows.append({"path": batch[j], "true": truth_names[files.labels[i + j]], "pred": names[top[0]],
                     "conf": float(pr[top[0]]), "top3": [(names[k], float(pr[k])) for k in top]})
    print(f"  {min(i + 32, len(files.paths))}/{len(files.paths)}", end="\r")
for r in rows:
    r["ok"] = r["true"] == r["pred"]
if args.backend:
    import sys
    sys.path.insert(0, str(Path(args.backend).expanduser().resolve()))
    import classifier  # the backend's own decision path (gate, open-set, not-sure threshold)
    for k, r in enumerate(rows):
        try:
            a = classifier.predict_leaf(Path(r["path"]).read_bytes())
            r["app"] = "answered" if a["label"] == classifier.MODEL_TO_TREATMENT_LABEL[r["true"]] else "answered wrong"
        except classifier.LowQualityImageError as e:
            m = str(e)
            r["app"] = ("not sure" if m == classifier.NOT_SURE_MESSAGE else
                        "not a leaf" if m == classifier.NOT_A_LEAF_MESSAGE else "not supported")
        if k % 200 == 0:
            print(f"  app check {k}/{len(rows)}", end="\r")
    from collections import Counter
    print("\nApp outcome:", dict(Counter(r["app"] for r in rows)))
print(f"\n{sum(r['ok'] for r in rows)}/{len(rows)} correct")

try:
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
except OSError:
    font = ImageFont.load_default()
TILE, TEXT = 180, 54


def tile(r):
    with Image.open(r["path"]) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((TILE, TILE))
    t = Image.new("RGB", (TILE + 8, TILE + 8 + TEXT), "white")
    border = (40, 160, 60) if r["ok"] else (210, 40, 40)
    ImageDraw.Draw(t).rectangle([0, 0, TILE + 7, TILE + 7], fill=border)
    t.paste(im, (4 + (TILE - im.width) // 2, 4 + (TILE - im.height) // 2))
    d = ImageDraw.Draw(t)
    d.text((4, TILE + 10), f"true: {r['true'][:26]}", fill="black", font=font)
    d.text((4, TILE + 26), f"pred: {r['pred'][:26]}", fill=border, font=font)
    d.text((4, TILE + 42), f"confidence {r['conf']:.0%}" + (f"  app: {r['app']}" if "app" in r else ""),
           fill="black", font=font)
    return t


def sheet(items, cols, title, path):
    n_rows = max(1, -(-len(items) // cols))
    w, h = cols * (TILE + 12) + 10, n_rows * (TILE + TEXT + 14) + 40
    s = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(s).text((10, 10), title, fill="black", font=font)
    for k, r in enumerate(items):
        s.paste(tile(r), (10 + (k % cols) * (TILE + 12), 36 + (k // cols) * (TILE + TEXT + 14)))
    s.save(path)


written = []
rng = np.random.default_rng(0)
for crop in ac.CROP_NAMES:
    items = []
    for c in [n for n in truth_names if ac.crop_of_class(n) == crop]:
        ok = [r for r in rows if r["true"] == c and r["ok"]]
        items += [ok[k] for k in rng.permutation(len(ok))[:args.per_class]]
    if items:
        p = out / f"gallery{args.suffix}_{crop.lower()}.png"
        sheet(items, args.per_class, f"{crop}: correctly classified test photos ({args.per_class} per class)", p)
        written.append(p.name)
wrong = sorted((r for r in rows if not r["ok"]), key=lambda r: (r["true"], -r["conf"]))
for page in range(0, min(len(wrong), args.max_wrong), 50):
    p = out / f"wrong_predictions{args.suffix}_{page // 50 + 1}.png"
    sheet(wrong[page:page + 50], 5, f"Misclassified test photos {page + 1}-{min(page + 50, len(wrong))} "
          f"of {len(wrong)} (sorted by true class)", p)
    written.append(p.name)

H = ["<!doctype html><meta charset='utf-8'><title>Test photo gallery</title>",
     "<style>body{font-family:-apple-system,sans-serif;margin:20px}figure{display:inline-block;width:200px;"
     "margin:6px;vertical-align:top;font-size:12px}img{width:192px;height:192px;object-fit:contain;"
     "border:4px solid}.ok img{border-color:#2a3}.bad img{border-color:#d22}.bad b{color:#d22}"
     "body.only-wrong .ok{display:none}</style>",
     f"<h1>Disease model on the test photos</h1><p>Model: {html.escape(str(run))}<br>"
     f"{sum(r['ok'] for r in rows)} of {len(rows)} correct ({np.mean([r['ok'] for r in rows]):.2%}). "
     f"Photos are shown from {html.escape(str(data_dir))}.</p>",
     ("<p>What the app answers (leaf gate, unknown-plant check and not-sure threshold): "
      + ", ".join(f"{k}: {v}" for k, v in sorted(__import__('collections').Counter(r['app'] for r in rows).items()))
      + "</p>" if args.backend else ""),
     "<label><input type=checkbox onchange=\"document.body.classList.toggle('only-wrong',this.checked)\"> "
     "Show only the wrong predictions</label><br>"]
for c in truth_names:
    rs = [r for r in rows if r["true"] == c]
    H.append(f"<h2>{html.escape(c)} ({sum(r['ok'] for r in rs)}/{len(rs)} correct)</h2>")
    for r in rs:
        t3 = "<br>".join(f"{html.escape(n)} {p:.0%}" for n, p in r["top3"])
        H.append(f"<figure class='{'ok' if r['ok'] else 'bad'}'><img loading=lazy src='"
                 f"{Path(r['path']).resolve().as_uri()}'><figcaption>{'✓' if r['ok'] else '✗'} "
                 f"<b>{html.escape(r['pred'])}</b> {r['conf']:.0%}<br>"
                 + (f"app: {html.escape(r['app'])}<br>" if "app" in r else "") + f"<small>top-3:<br>{t3}</small>"
                 "</figcaption></figure>")
(out / f"gallery{args.suffix}.html").write_text("\n".join(H), encoding="utf-8")
written.append(f"gallery{args.suffix}.html")
json.dump(rows, open(out / f"test_predictions{args.suffix}.json", "w"), indent=1)
print("Wrote " + ", ".join(written) + f" in {out}")
