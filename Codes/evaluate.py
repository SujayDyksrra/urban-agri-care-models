"""Score one or more models on the test photos, exactly as the app's backend would.

    python Codes/evaluate.py --task disease --model models/runs/<run>/disease_classifier.tflite
    python Codes/evaluate.py --task disease --model models/urban_agri_care_finetuned.keras \\
                             --model models/runs/<run>/disease_classifier.tflite      # compare old vs new
    python Codes/evaluate.py --task crop --model models/runs/<run>/crop_classifier.tflite
    python Codes/evaluate.py --model <model> --folder my_phone_photos   # <class name>/ sub-folders

Photos are opened, rotated (EXIF), resized and scaled with the same code as
backend/classifier.py, so the numbers match what the app will do.

For each model it writes evaluation_results/<model name>/ with:
  report.txt          accuracy, top-3, macro F1, per-dataset and per-class scores,
                      most common mix-ups (and, for disease models, how well it
                      tells healthy from diseased and which crop it is)
  confusion_matrix.csv / .png
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import agri_common as ac


def _names_for(model_path: Path, task: str, names_file: str | None) -> list[str]:
    """Class order of a model: an explicit file, a names file next to it, or the default."""
    if names_file:
        return json.loads(Path(names_file).read_text(encoding="utf-8"))
    for cand in (ac.BACKEND_FILES[task][1], "class_names.json" if task == "disease" else "crop_names.json"):
        f = model_path.parent / cand
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
    return ac.class_names_for(task)


def evaluate(model_path, task: str, data_dir: Path, split: str = "test", out_dir: Path | None = None,
             names_file: str | None = None, limit_per_class: int = 0, seed: int = 42,
             batch: int = 32, quiet: bool = False, folder: str | None = None) -> dict:
    import model_io

    model_path = Path(model_path)
    predictor = model_io.Predictor(model_path)
    model_names = _names_for(model_path, task, names_file)
    if predictor.num_classes != len(model_names):
        raise SystemExit(f"{model_path.name} outputs {predictor.num_classes} classes but its names file "
                         f"lists {len(model_names)}. Use --names with the right file.")
    truth_names = ac.class_names_for(task, data_dir)
    listing = ac.list_folder(Path(folder), task, data_dir) if folder else ac.list_split(Path(data_dir), split, task)
    files = ac.limit_split(listing, limit_per_class, seed)
    if folder:
        split = Path(folder).name
    if not files.paths:
        raise SystemExit(f"No photos found in the {split} split.")

    probs, kept = [], []
    for start in range(0, len(files.paths), batch):
        imgs, idx = [], []
        for i in range(start, min(start + batch, len(files.paths))):
            try:
                imgs.append(ac.scale_pixels(ac.load_image_pil(files.paths[i])))
                idx.append(i)
            except Exception as e:
                print(f"  skipped unreadable photo {files.paths[i]} ({e})")
        if imgs:
            probs.append(predictor(np.stack(imgs)))
            kept += idx
        if not quiet and (start // batch) % 20 == 0:
            print(f"  {min(start + batch, len(files.paths))}/{len(files.paths)} photos", end="\r")
    probs = np.concatenate(probs)
    truth = [truth_names[files.labels[i]] for i in kept]
    order = np.argsort(-probs, axis=1)
    pred = [model_names[o[0]] for o in order]
    top3 = [{model_names[j] for j in o[:3]} for o in order]
    sources = [files.sources[i] for i in kept]

    n = len(truth)
    correct = np.array([t == p for t, p in zip(truth, pred)])
    acc = float(correct.mean())
    acc3 = float(np.mean([t in s for t, s in zip(truth, top3)]))

    labels = truth_names
    rows, f1s = [], []
    for c in labels:
        tp = sum(1 for t, p in zip(truth, pred) if t == c and p == c)
        sup = sum(1 for t in truth if t == c)
        npred = sum(1 for p in pred if p == c)
        prec = tp / npred if npred else 0.0
        rec = tp / sup if sup else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if sup:
            f1s.append(f1)
        rows.append((c, prec, rec, f1, sup, npred))
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    title = f"{model_path.parent.name}/{model_path.name}"
    out = [f"Model: {model_path}", f"Runs as: {predictor.kind}", f"Task: {task}, split: {split}",
           f"Photos: {n}", "",
           f"Accuracy (top-1):  {acc:.2%}", f"Top-3 accuracy:    {acc3:.2%}", f"Macro F1:          {macro_f1:.4f}"]
    by_src = Counter(sources)
    out.append("\nPer dataset:")
    for s in sorted(by_src):
        if by_src[s]:
            a = np.mean([c for c, src in zip(correct, sources) if src == s])
            out.append(f"  {s:24s} {a:7.2%}  ({by_src[s]} photos)")
    if task == "disease":
        hv = np.mean([ac.is_healthy(t) == ac.is_healthy(p) for t, p in zip(truth, pred)])
        missed = [t for t, p in zip(truth, pred) if not ac.is_healthy(t) and ac.is_healthy(p)]
        n_dis = sum(not ac.is_healthy(t) for t in truth)
        crop = np.mean([ac.crop_of_class(t) == ac.crop_of_class(p) for t, p in zip(truth, pred)])
        out += ["", f"Healthy vs diseased correct: {hv:.2%}",
                f"Diseased leaves called healthy: {len(missed)} of {n_dis}"
                f" ({len(missed) / max(n_dis, 1):.1%})",
                f"Right crop:                  {crop:.2%}"]
    out += ["", f"{'class':45s} {'precision':>9s} {'recall':>7s} {'f1':>6s} {'photos':>7s}"]
    for c, p_, r_, f_, s_, _ in sorted((r for r in rows if r[4] or r[5]), key=lambda r: r[3]):
        out.append(f"{c:45s} {p_:9.3f} {r_:7.3f} {f_:6.3f} {s_:7d}")
    out.append("(sorted worst first)")
    mistakes = Counter((t, p) for t, p in zip(truth, pred) if t != p)
    if mistakes:
        out.append("\nMost common mix-ups (true -> predicted):")
        for (t, p), k in mistakes.most_common(15):
            out.append(f"  {k:5d}  {t} -> {p}")
    report = "\n".join(out)
    if not quiet:
        print(" " * 40, end="\r")
        print(report)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{split}_report.txt").write_text(report + "\n", encoding="utf-8")
        idx = {c: i for i, c in enumerate(labels)}
        cm = np.zeros((len(labels), len(labels)), dtype=int)
        for t, p in zip(truth, pred):
            if p in idx:
                cm[idx[t], idx[p]] += 1
        with open(out_dir / f"{split}_confusion_matrix.csv", "w", encoding="utf-8") as f:
            f.write("true \\ predicted," + ",".join(f'"{c}"' for c in labels) + "\n")
            for c, row in zip(labels, cm):
                f.write(f'"{c}",' + ",".join(map(str, row)) + "\n")
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            size = 6 + len(labels) * 0.45
            fig, ax = plt.subplots(figsize=(size, size))
            norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
            ax.set_yticks(range(len(labels)), labels, fontsize=8)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    if cm[i, j]:
                        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                                color="white" if norm[i, j] > 0.5 else "black")
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"{title}: accuracy {acc:.1%}")
            fig.tight_layout()
            fig.savefig(out_dir / f"{split}_confusion_matrix.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            print(f"(Skipped the confusion-matrix picture: {e})")
        if not quiet:
            print(f"\nSaved the report and confusion matrix in {out_dir}")

    return {"model": str(model_path), "accuracy": acc, "top3": acc3, "macro_f1": macro_f1, "images": n,
            "report": report}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=["disease", "crop"], default="disease")
    ap.add_argument("--model", action="append", required=True,
                    help=".tflite, .keras or .h5 file; repeat to compare several models")
    ap.add_argument("--names", default=None, help="class-names json (default: the one next to the model)")
    ap.add_argument("--data", default=str(ac.DEFAULT_DATA_DIR))
    ap.add_argument("--split", default="test", choices=list(ac.SPLITS))
    ap.add_argument("--folder", default=None,
                    help="score a folder of your own photos instead: <folder>/<class name>/*.jpg")
    ap.add_argument("--limit-per-class", type=int, default=0)
    ap.add_argument("--out", default=None, help="results folder (default: evaluation_results/<model>)")
    args = ap.parse_args()

    results = []
    for m in args.model:
        m = Path(m)
        if not m.exists():
            raise SystemExit(f"Model file not found: {m}")
        print(f"\n{'=' * 70}\nEvaluating {m}")
        base = Path(args.out) if args.out else ac.PROJECT / "evaluation_results"
        out_dir = base / f"{m.parent.name}__{m.stem}"
        results.append(evaluate(m, args.task, Path(args.data), args.split, out_dir, args.names,
                                args.limit_per_class, folder=args.folder))
    if len(results) > 1:
        print(f"\n{'=' * 70}\nComparison ({args.split} split)")
        print(f"{'model':60s} {'top-1':>7s} {'top-3':>7s} {'macro F1':>9s}")
        for r in sorted(results, key=lambda r: -r["accuracy"]):
            print(f"{r['model'][-60:]:60s} {r['accuracy']:7.2%} {r['top3']:7.2%} {r['macro_f1']:9.4f}")


if __name__ == "__main__":
    main()
