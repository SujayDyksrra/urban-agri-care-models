"""Gather the results of the trained models into one folder with charts and summary.md.

    python Codes/morning_report.py --disease-run models/runs/disease_X --crop-run models/runs/crop_Y \\
        [--gate-run models/runs/gate_Z] [--old-disease models/urban_agri_care_finetuned.keras] \\
        [--old-crop models/crop_classifier.keras] [--out evaluation_results/morning_report]

It reads what train.py, evaluate.py, train_gate.py, openset.py and
confidence_threshold.py wrote, and never re-trains or changes a model.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import agri_common as ac  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--disease-run", required=True)
ap.add_argument("--crop-run", required=True)
ap.add_argument("--gate-run", default=None)
ap.add_argument("--old-disease", default=str(ac.MODELS_DIR / "urban_agri_care_finetuned.keras"))
ap.add_argument("--old-crop", default=str(ac.MODELS_DIR / "crop_classifier.keras"))
ap.add_argument("--evals", default=str(ac.PROJECT / "evaluation_results"))
ap.add_argument("--out", default=str(ac.PROJECT / "evaluation_results" / "morning_report"))
args = ap.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
evals = Path(args.evals)


def parse_report(path: Path) -> dict:
    """Numbers from an evaluate.py report."""
    if not path.exists():
        return {}
    t = path.read_text(encoding="utf-8")
    num = lambda pat: (float(m.group(1)) if (m := re.search(pat, t)) else None)  # noqa: E731
    r = {"accuracy": num(r"Accuracy \(top-1\):\s+([\d.]+)%"), "top3": num(r"Top-3 accuracy:\s+([\d.]+)%"),
         "macro_f1": num(r"Macro F1:\s+([\d.]+)"), "healthy_vs_diseased": num(r"Healthy vs diseased correct: ([\d.]+)%"),
         "right_crop": num(r"Right crop:\s+([\d.]+)%"), "photos": num(r"Photos: (\d+)"),
         "per_dataset": {m.group(1): float(m.group(2)) for m in
                         re.finditer(r"^  (\S+)\s+([\d.]+)%\s+\(\d+ photos\)", t, re.M)},
         "classes": {}, "mixups": re.findall(r"^\s+(\d+)\s+(.+?) -> (.+)$", t, re.M), "text": t}
    for m in re.finditer(r"^(.+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)$", t, re.M):
        r["classes"][m.group(1).strip()] = tuple(float(m.group(i)) for i in (2, 3, 4)) + (int(m.group(5)),)
    return r


def per_crop_accuracy(cm_csv: Path, task: str) -> dict:
    if not cm_csv.exists():
        return {}
    rows = list(csv.reader(open(cm_csv, encoding="utf-8")))
    labels = rows[0][1:]
    m = np.array([[int(x) for x in r[1:]] for r in rows[1:]])
    crop = (lambda c: c) if task == "crop" else ac.crop_of_class
    out_ = {}
    for cr in ac.CROP_NAMES:
        idx = [i for i, c in enumerate(labels) if crop(c) == cr]
        if idx and m[idx].sum():
            out_[cr] = 100.0 * sum(m[i, i] for i in idx) / m[idx].sum()
    return out_


def copy(src: Path, name: str):
    if src.exists():
        shutil.copy2(src, out / name)
        return name
    return None


runs = {"disease": Path(args.disease_run), "crop": Path(args.crop_run)}
new = {k: parse_report(r / "test_report.txt") for k, r in runs.items()}
old_paths = {"disease": Path(args.old_disease), "crop": Path(args.old_crop)}
old = {k: parse_report(evals / f"{p.parent.name}__{p.stem}" / "test_report.txt") for k, p in old_paths.items()}
new_eval = {k: parse_report(evals / f"{r.name}__{k}_classifier" / "test_report.txt") for k, r in runs.items()}
for k in runs:  # the comparison run scores the same .tflite; fall back to the run's own report
    if not new_eval[k]:
        new_eval[k] = new[k]

files = []
for k, r in runs.items():
    files += [copy(r / "history.png", f"{k}_training_curves.png"),
              copy(r / "test_confusion_matrix.png", f"{k}_confusion_matrix.png"),
              copy(r / "test_report.txt", f"{k}_test_report.txt")]
gate = Path(args.gate_run) if args.gate_run else None
if gate:
    files += [copy(gate / "history.png", "gate_training_curves.png"),
              copy(gate / "test_confusion_matrix.png", "gate_confusion_matrix.png"),
              copy(gate / "test_report.txt", "gate_test_report.txt")]
d = runs["disease"]
files += [copy(d / "openset_report.txt", "unsupported_leaf_openset_report.txt"),
          copy(d / "confidence_threshold.txt", "disease_confidence_threshold.txt")]

# Per-class precision / recall / F1 of the new disease model
cls = new["disease"].get("classes", {})
if cls:
    names = sorted(cls, key=lambda c: cls[c][1])
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(names) + 1.5))
    for i, (lab, col) in enumerate([("precision", "#4C78A8"), ("recall", "#F58518"), ("F1", "#54A24B")]):
        ax.barh(y + (i - 1) * 0.27, [cls[c][i] for c in names], height=0.27, label=lab, color=col)
    ax.set_yticks(y, names, fontsize=8)
    ax.set_xlim(0, 1)
    ax.axvline(0.85, color="grey", ls="--", lw=1)
    ax.set_xlabel("score on test photos (dashed line: 0.85)")
    ax.set_title("New disease model: per-class precision, recall and F1 (worst recall at the top)")
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "disease_per_class_scores.png", dpi=150)
    plt.close(fig)
    files.append("disease_per_class_scores.png")

# Old vs new
crops = {k: {"old": per_crop_accuracy(evals / f"{old_paths[k].parent.name}__{old_paths[k].stem}" / "test_confusion_matrix.csv", k),
             "new": per_crop_accuracy(runs[k] / "test_confusion_matrix.csv", k)} for k in runs}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, k in zip(axes, runs):
    labels = ["accuracy", "macro F1 x100"] + [f"{c}" for c in ac.CROP_NAMES]
    o = [old[k].get("accuracy") or 0, (old[k].get("macro_f1") or 0) * 100] + [crops[k]["old"].get(c, 0) for c in ac.CROP_NAMES]
    n = [new_eval[k].get("accuracy") or 0, (new_eval[k].get("macro_f1") or 0) * 100] + [crops[k]["new"].get(c, 0) for c in ac.CROP_NAMES]
    x = np.arange(len(labels))
    ax.bar(x - 0.2, o, 0.4, label="old model", color="#BAB0AC")
    ax.bar(x + 0.2, n, 0.4, label="new model", color="#4C78A8")
    for xi, v in zip(x + 0.2, n):
        ax.text(xi, v + 1, f"{v:.0f}", ha="center", fontsize=7)
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylim(0, 105)
    ax.set_title(f"{k} model: old vs new on the same test photos (%)")
    ax.legend()
fig.tight_layout()
fig.savefig(out / "old_vs_new.png", dpi=150)
plt.close(fig)
files.append("old_vs_new.png")

# summary.md
def pct(v):
    return "n/a" if v is None else f"{v:.2f}%"


L = ["# Urban Agri-Care models: results", "",
     "All scores are on the TEST photos, which were never used for training or for choosing the model.",
     "Validation photos decided when training stopped. Nothing has been put into the app yet.", ""]
for k in runs:
    o, n = old[k], new_eval[k]
    L += [f"## {k.capitalize()} model", "", f"Run folder: `{runs[k]}`", "",
          "| | Old model | New model |", "|---|---:|---:|",
          f"| Accuracy (top-1) | {pct(o.get('accuracy'))} | {pct(n.get('accuracy'))} |",
          f"| Top-3 accuracy | {pct(o.get('top3'))} | {pct(n.get('top3'))} |",
          f"| Macro F1 | {o.get('macro_f1') or 'n/a'} | {n.get('macro_f1') or 'n/a'} |"]
    if k == "disease":
        L += [f"| Healthy vs diseased | {pct(o.get('healthy_vs_diseased'))} | {pct(n.get('healthy_vs_diseased'))} |",
              f"| Right crop | {pct(o.get('right_crop'))} | {pct(n.get('right_crop'))} |"]
    for c in ac.CROP_NAMES:
        L.append(f"| {c} accuracy | {pct(crops[k]['old'].get(c))} | {pct(crops[k]['new'].get(c))} |")
    L += ["", f"Test photos: {int(n.get('photos') or 0)}. The old model was trained on different (leaky) splits "
          "and knows 29 classes; both are scored on the same new test photos.", ""]
    c = new[k].get("classes", {})
    if c:
        L += ["Per class (new model, worst recall first):", "",
              "| Class | Precision | Recall | F1 | Test photos |", "|---|---:|---:|---:|---:|"]
        L += [f"| {name} | {v[0]:.3f} | {v[1]:.3f} | {v[2]:.3f} | {v[3]} |"
              for name, v in sorted(c.items(), key=lambda kv: kv[1][1])]
        L.append("")
    if new[k].get("mixups"):
        L += ["Most common mix-ups (true -> predicted):", ""]
        L += [f"- {cnt} x {t} -> {p}" for cnt, t, p in new[k]["mixups"][:10]] + [""]
for title, f in [("Not-a-leaf / unsupported-leaf gate", gate / "test_report.txt" if gate else None),
                 ("Unsupported-leaf check on the disease model's features (open set)", d / "openset_report.txt"),
                 ("'Not sure, retake the photo' confidence threshold (chosen on validation)", d / "confidence_threshold.txt")]:
    if f and Path(f).exists():
        L += [f"## {title}", "", "```", Path(f).read_text(encoding="utf-8").strip(), "```", ""]
L += ["## Proposed app behaviour (not built into the app yet)", "",
      "1. Gate says the photo is not a leaf -> \"This isn't a plant leaf. Please scan a leaf.\"",
      "2. Gate says another plant's leaf, or the open-set check finds the photo far from every class -> "
      "\"This leaf isn't one of our supported plants (chilli, pepper, potato, rice, tomato).\"",
      "3. Disease model's confidence below the threshold -> \"Not sure, please retake the photo in good light.\"",
      "4. Crop model disagrees with the disease model's crop -> show the result with lower confidence.",
      "5. Otherwise -> the disease (or healthy) and its treatment.", "",
      "## Files in this folder", ""] + [f"- `{f}`" for f in files if f]
(out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print(f"Wrote {out / 'summary.md'} and {len([f for f in files if f])} files in {out}")
