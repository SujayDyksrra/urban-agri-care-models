"""Put together the files the backend needs, with decision.json (which checks to use).

    python Codes/build_decision.py --disease-run models/runs/disease_X --crop-run models/runs/crop_Y \
        --gate-run models/runs/gate_Z --out models/backend_bundle

Every setting comes from VALIDATION photos; test numbers are only used as a
sanity check that turns a check off if it would turn away too many real leaves:
  * gate: threshold_not_supported from train_gate.py (<= 1% of validation leaves
    rejected). Used if its test false-reject rate is <= --max-reject.
  * open-set: the accept zone holding --openset-keep of each class's validation
    photos (default 99%). Used if its test flag rate is <= --max-reject + 1 pt.
  * confidence: the highest threshold (steps of 0.05) that leaves at most
    --max-unsure of validation photos below it.
The bundle folder is new (refuses to overwrite) and holds:
disease_classifier.tflite, disease_class_names.json, crop_classifier.tflite,
crop_names.json, gate_classifier.tflite, gate_names.json, decision.json, README.txt.
"""
import argparse, json, re, shutil, sys
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--disease-run", required=True)
ap.add_argument("--crop-run", required=True)
ap.add_argument("--gate-run", default=None)
ap.add_argument("--out", required=True)
ap.add_argument("--openset-keep", type=float, default=0.99)
ap.add_argument("--max-reject", type=float, default=0.02)
ap.add_argument("--max-unsure", type=float, default=0.03)
a = ap.parse_args()

D, C = Path(a.disease_run), Path(a.crop_run)
G = Path(a.gate_run) if a.gate_run else None
out = Path(a.out)
if out.exists():
    sys.exit(f"{out} already exists; pick a new --out")
out.mkdir(parents=True)
names = json.loads((D / "disease_class_names.json").read_text())
decision = {"disease_run": str(D), "crop_run": str(C), "gate_run": str(G) if G else None}
notes = []

# gate
decision["use_gate"] = False
if G and (G / "gate_classifier.tflite").exists():
    meta = json.loads((G / "metadata.json").read_text())
    fr = meta["test"]["false_reject"]
    decision["gate"] = {"threshold_not_supported": meta["threshold_not_supported"],
                        "test_false_reject": fr, "test_false_accept": meta["test"]["false_accept"]}
    if fr <= a.max_reject:
        decision["use_gate"] = True
        shutil.copy2(G / "gate_classifier.tflite", out)
        shutil.copy2(G / "gate_names.json", out)
        notes.append(f"gate ON: threshold {meta['threshold_not_supported']}, test false reject {fr:.2%}, "
                     f"false accept {meta['test']['false_accept']:.2%}")
    else:
        notes.append(f"gate OFF: test false reject {fr:.2%} > {a.max_reject:.0%}")
else:
    notes.append("gate OFF: no gate run")

# open-set
decision["use_openset"] = False
oj = D / "openset.json"
if oj.exists() and (D / "disease_openset.tflite").exists():
    o = json.loads(oj.read_text())
    opt = min(o.get("options", []), key=lambda x: abs(x["keep"] - a.openset_keep), default=None)
    if opt is None:
        opt = {"keep": o["keep"], "thresholds": o["thresholds"],
               "supported_test_flagged": o["results"]["supported_test_flagged"], "unseen": {}}
    if o["classes"] != names:
        sys.exit("openset.json classes differ from the disease model's")
    decision["openset"] = {"keep": opt["keep"], "classes": o["classes"], "centroids": o["centroids"],
                           "thresholds": opt["thresholds"], "test_flagged": opt["supported_test_flagged"],
                           "unseen_flagged": opt["unseen"]}
    if opt["supported_test_flagged"] <= a.max_reject + 0.01:
        decision["use_openset"] = True
        shutil.copy2(D / "disease_openset.tflite", out / "disease_classifier.tflite")
        notes.append(f"open-set ON: keep {opt['keep']}, test leaves flagged {opt['supported_test_flagged']:.2%}, "
                     + ", ".join(f"{Path(k).name} caught {v:.2%}" for k, v in opt["unseen"].items()))
    else:
        notes.append(f"open-set OFF: would flag {opt['supported_test_flagged']:.2%} of test leaves")
else:
    notes.append("open-set OFF: not run")
if not decision["use_openset"]:
    shutil.copy2(D / "disease_classifier.tflite", out / "disease_classifier.tflite")
shutil.copy2(D / "disease_class_names.json", out)

# confidence
ct = D / "confidence_threshold.txt"
decision["confidence_threshold"] = None
if ct.exists():
    best = None
    for line in ct.read_text().splitlines():
        m = re.match(r"\s*([\d.]+)\s+([\d.]+)%\s+([\d.]+)%\s*$", line)
        if m and float(m.group(3)) / 100 <= a.max_unsure:
            best = float(m.group(1))
    if best:
        decision["confidence_threshold"] = best
        notes.append(f"not-sure threshold {best:.2f} (<= {a.max_unsure:.0%} of validation photos below it)")
if decision["confidence_threshold"] is None:
    notes.append("not-sure threshold OFF")

shutil.copy2(C / "crop_classifier.tflite", out)
shutil.copy2(C / "crop_names.json" if (C / "crop_names.json").exists() else C / "crop_class_names.json",
             out / "crop_names.json")
decision["notes"] = notes
(out / "decision.json").write_text(json.dumps(decision, indent=1))
(out / "README.txt").write_text("Backend model bundle\n\n" + "\n".join(notes) + "\n")
print("\n".join(notes))
print(f"Wrote {out}")
