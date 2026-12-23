"""Build evaluation_results/FINAL_REPORTS/index.html: every model version on one page.

    python Codes/build_final_report.py

Reads the evaluate.py reports in FINAL_REPORTS/<version>/<test set>/ (made by FINAL_REPORTS/run_evaluations.sh),
the per-class table, the preprocessing test, the gate test and the app check, draws the comparison charts into
FINAL_REPORTS/charts/ and writes index.html and README.txt. Everything the page shows is inside FINAL_REPORTS
(links are relative), except the photos in the gallery, which link to the Datasets folder on this Mac.
"""
from __future__ import annotations

import csv
import html
import json
import re
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

P = Path(__file__).resolve().parents[1]
F = P / "evaluation_results" / "FINAL_REPORTS"
CH = F / "charts"
CH.mkdir(parents=True, exist_ok=True)
SETS = [("normal_test", "Normal test set"), ("phone_style", "Phone-style test"), ("plantdoc", "PlantDoc field photos")]
VERSIONS = [
    ("v1", "Teammate's first model (older, not used)", "models/urban_agri_care_finetuned.keras",
     "29 classes (incl. 3 chilli classes later dropped for lack of public data). Original Kaggle/PlantVillage data, before cleaning.",
     "Dec 2026 (before 10 Dec)", None),
    ("v2", "Rebuilt pipeline, 26 classes (older, not used)", "models/runs/disease_20261213-2155",
     "Cleaned Datasets v2 (31,119 photos): PlantVillage, Kaggle chilli, Mendeley chilli/potato, Kaggle Rice_Leaf_AUG. "
     "Missing the 7,219 Mendeley rice photos.", "13 Dec 2026", "models/runs/disease_20261213-2155/history.png"),
    ("v3", "Full dataset (older; was the app model until 21 Dec)", "models/runs/disease_20261214-0358",
     "Datasets_v3 (38,338 photos) = v2 + Mendeley rice zfwkkdj6dk.", "14 Dec 2026", "models/runs/disease_20261214-0358/history.png"),
    ("run1", "Real-world fine-tune 1 (older, not used)", "models/runs/disease_rw_20261221-1910",
     "Starts from v3; same training photos with phone-camera augmentation (busy backgrounds, light, blur, noise, JPEG). "
     "Picks the epoch with the best clean + phone-style validation accuracy.", "21 Dec 2026", None),
    ("run2", "Real-world fine-tune 2 = v4, THE APP MODEL (since 22 Dec)", "models/runs/disease_rw2",
     "Starts from run 1's best; gentler augmentation; keeps only epochs whose clean validation accuracy is within "
     "0.7 pt of v3, then picks the best phone-style accuracy.", "21 Dec 2026", None),
]
COLORS = {"v1": "#9aa0a6", "v2": "#7baaf7", "v3": "#3367d6", "run1": "#f6b26b", "run2": "#2e9e5b"}


def parse_report(path: Path) -> dict | None:
    if not path.exists():
        return None
    t = path.read_text()
    g = lambda pat: (m.group(1) if (m := re.search(pat, t)) else None)  # noqa: E731
    classes = []
    for m in re.finditer(r"^(\S.*?)\s{2,}([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)\s*$", t, re.M):
        classes.append({"class": m.group(1).strip(), "precision": float(m.group(2)), "recall": float(m.group(3)),
                        "f1": float(m.group(4)), "photos": int(m.group(5))})
    n = sum(c["photos"] for c in classes) or 1
    wavg = lambda k: sum(c[k] * c["photos"] for c in classes) / n  # noqa: E731
    mavg = lambda k: sum(c[k] for c in classes) / max(1, len(classes))  # noqa: E731
    return {"text": t, "acc": float(g(r"Accuracy \(top-1\):\s+([\d.]+)%")), "top3": float(g(r"Top-3 accuracy:\s+([\d.]+)%")),
            "macro_f1": float(g(r"Macro F1:\s+([\d.]+)")), "right_crop": float(g(r"Right crop:\s+([\d.]+)%") or "nan"),
            "photos": int(g(r"Photos: (\d+)")), "classes": classes,
            "macro_p": mavg("precision"), "macro_r": mavg("recall"),
            "w_p": wavg("precision"), "w_r": wavg("recall"), "w_f1": wavg("f1")}


def report_dir(ver, s):
    d = F / ver / s
    subs = [x for x in d.iterdir() if x.is_dir()] if d.exists() else []
    return subs[0] if subs else None


R = {}
for ver, *_ in VERSIONS:
    for s, _ in SETS:
        d = report_dir(ver, s)
        R[(ver, s)] = parse_report(d / "test_report.txt") if d else None


def rel(p: Path) -> str:
    return str(p.relative_to(F))


def crop_of(c):
    c = c.lower()
    for crop in ("tomato", "potato", "pepper", "chilli"):
        if c.startswith(crop):
            return crop.capitalize()
    return "Rice"


# ---- charts
def bar_chart(fname, title, ylabel, groups, values, ylim=None):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    vers = [v for v, *_ in VERSIONS]
    w = 0.8 / len(vers)
    for i, v in enumerate(vers):
        xs = [j + (i - (len(vers) - 1) / 2) * w for j in range(len(groups))]
        ys = [values.get((v, g)) for g in groups]
        ys = [y if y is not None else 0 for y in ys]
        b = ax.bar(xs, ys, w, label=v, color=COLORS[v])
        ax.bar_label(b, [f"{y:.1f}" if y else "" for y in ys], fontsize=7, padding=1)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(CH / fname, dpi=150)
    plt.close(fig)


labels = [l for _, l in SETS]
bar_chart("accuracy_by_test_set.png", "Top-1 accuracy by test set", "accuracy (%)", labels,
          {(v, l): R[(v, s)]["acc"] for v, *_ in VERSIONS for s, l in SETS if R[(v, s)]}, (0, 105))
bar_chart("macro_f1_by_test_set.png", "Macro F1 by test set", "macro F1 (x100)", labels,
          {(v, l): 100 * R[(v, s)]["macro_f1"] for v, *_ in VERSIONS for s, l in SETS if R[(v, s)]}, (0, 105))
crops = ["Tomato", "Potato", "Pepper", "Chilli", "Rice"]
for s, l in SETS[:2]:
    vals = {}
    for v, *_ in VERSIONS:
        r = R[(v, s)]
        if not r:
            continue
        for c in crops:
            cl = [x for x in r["classes"] if crop_of(x["class"]) == c]
            n = sum(x["photos"] for x in cl)
            if n:
                vals[(v, c)] = 100 * sum(x["recall"] * x["photos"] for x in cl) / n
    bar_chart(f"per_crop_accuracy_{s}.png", f"Accuracy per crop, {l}", "accuracy (%)", crops, vals, (0, 105))


# training curves for run 1 / run 2 (no Keras validation columns: selection used its own scores)
def curves(ver, run, log):
    rows = list(csv.DictReader(open(P / run / "training_log.csv")))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    axes[0].plot([float(r["accuracy"]) for r in rows], label="train accuracy")
    axes[1].plot([float(r["loss"]) for r in rows], label="train loss")
    lp = P / log
    if lp.exists():
        t = lp.read_text()
        sc = [float(m.group(1)) for m in re.finditer(r"val_accuracy: ([\d.]+)", t)] or \
             [float(m.group(1)) for m in re.finditer(r"phone-style valid ([\d.]+)\)", t)][1:]
        cl = [float(m.group(1)) for m in re.finditer(r"epoch \d+: score [\d.]+ \(clean valid ([\d.]+)", t)]
        if sc:
            axes[0].plot(sc, label="validation (clean + phone)" if ver == "run1" else "phone-style validation")
        if cl:
            axes[0].plot(cl, label="clean validation")
    for ax, k in zip(axes, ("accuracy", "loss")):
        ax.set_title(f"{ver}: {k}")
        ax.set_xlabel("short epoch (250 batches)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CH / f"training_curves_{ver}.png", dpi=120)
    plt.close(fig)


curves("run1", "models/runs/disease_rw_20261221-1910", "logs/03_realworld_run1_run2/realworld_train_resume.log"
       if (P / "logs/03_realworld_run1_run2/realworld_train_resume.log").exists() else "realworld_train_resume.log")
curves("run2", "models/runs/disease_rw2", "logs/03_realworld_run1_run2/realworld_train_run2.log"
       if (P / "logs/03_realworld_run1_run2/realworld_train_run2.log").exists() else "realworld_train_run2.log")
hist = json.loads((P / "models/training_history.json").read_text())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
for ax, k in zip(axes, ("accuracy", "loss")):
    ax.plot(hist[k], label="train")
    ax.plot(hist["val_" + k], label="validation")
    ax.set_title(f"v1: {k}")
    ax.set_xlabel("epoch")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(CH / "training_curves_v1.png", dpi=120)
plt.close(fig)
for ver, run in (("v2", "models/runs/disease_20261213-2155"), ("v3", "models/runs/disease_20261214-0358")):
    shutil.copy2(P / run / "history.png", CH / f"training_curves_{ver}.png")

# ---- page
css = """body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1f2328}
main{max-width:1150px;margin:auto;padding:24px}h1{margin:0 0 4px}h2{margin-top:36px;border-bottom:2px solid #dde;padding-bottom:4px}
table{border-collapse:collapse;background:#fff;margin:8px 0 16px;font-size:13px}td,th{border:1px solid #dde;padding:4px 8px;text-align:right}
th{background:#eef1f5}td:first-child,th:first-child{text-align:left}.best{background:#e3f5e9;font-weight:600}
img{max-width:100%;background:#fff;border:1px solid #dde;margin:6px 0}pre{background:#fff;border:1px solid #dde;padding:10px;overflow:auto;font-size:12px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:12px}details{margin:8px 0}summary{cursor:pointer;font-weight:600}
.note{color:#555;font-size:13px}nav a{margin-right:12px}"""
h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Urban Agri-Care: final model reports</title><style>{css}</style></head><body><main>",
     "<h1>Urban Agri-Care: final model reports</h1><p class='note'>The five main disease-model versions (v1 to run 2) scored the same way "
     "(Codes/evaluate.py, the backend's own image code) on the same photos.</p>",
     "<nav><a href='#current'>Current app</a><a href='#where'>Where everything is</a><a href='#versions'>Versions</a><a href='#summary'>Results</a>"
     "<a href='#classes'>26 classes</a><a href='#details'>Per version</a><a href='#gate'>Leaf gate</a><a href='#app'>App check</a>"
     "<a href='#pre'>Preprocessing test</a><a href='#gallery'>Galleries</a><a href='#logs'>Logs</a></nav>"]

CUR = Path("evaluation_results/v4_accuracy_check/features/app_now_eval.json")
if CUR.exists():
    S = json.loads(CUR.read_text())["sets"]

    def _row(label, r):
        dz = r["kind|diseased"]
        return (f"<tr><td>{label}</td><td>{r['all']['n']}</td><td>{r['all']['alone_pct']:.1f}%</td><td><b>{r['all']['app_pct']:.1f}%</b></td>"
                f"<td>{r['kind|healthy']['alone_pct']:.1f}%</td><td><b>{r['kind|healthy']['app_pct']:.1f}%</b></td>"
                f"<td>{100 * dz['alone_called_healthy'] / dz['n']:.1f}%</td><td><b>{100 * dz['app_called_healthy'] / dz['n']:.1f}%</b></td></tr>")
    h.append("<h2 id='current'>Current app (Dec 23): v4 + plant-first + field add-on</h2>"
             "<p>The app runs <b>v4</b> (run 2; bundle models/backend_bundle_rw2 with the original leaf gate, crop model and decision.json) "
             "plus <b>field_head.npz</b>: small extra layers on v4's features (a disease layer for tomato, potato and bell pepper, one "
             "healthy-or-not layer, one is-this-a-field-photo layer). With the plant known, only that plant's classes compete. "
             "Numbers recomputed here from the saved model outputs with copies of the app's current field_head.py and field_head.npz "
             "(Codes/app_now_eval.py); first answer right, plant known.</p>"
             "<table><tr><th>photos</th><th>n</th><th>model alone</th><th>app (with add-on)</th><th>healthy right, alone</th>"
             "<th>healthy right, app</th><th>diseased called healthy, alone</th><th>diseased called healthy, app</th></tr>"
             + _row("Clean test", S["clean_test"]) + _row("Phone-style test", S["phone_style_test"])
             + _row("Real photos, all 4,364 (add-on trained on 11 of these 17 sources)", S["field_test"])
             + _row("Real photos the add-on never saw (1,955 from 6 sources)", S["field_test_addon_unseen"]) + "</table>"
             "<p class='note'>The fair real-photo figure is the last row, or the app's own leave-one-source-out figure (51.5% right, healthy right 83.5%, "
             "diseased called healthy 13%; backend/README.md). The add-on's mixing settings were chosen on these real photos, so new photos may score "
             "a little lower. Full tables: <a href='../v4_accuracy_check/real_world.html'>real_world.html</a>.</p>")

h.append("<h2 id='where'>Where everything is</h2><ul>"
         "<li><b>Live app model</b>: run 2 (v4-realworld) in ~/Desktop/urban-agri-care-frontend/backend/models "
         "(bundle: models/backend_bundle_rw2, with the original leaf gate) plus the field add-on field_head.npz (current app section above)</li>"
         "<li><b>This page</b>: evaluation_results/FINAL_REPORTS/index.html (charts as PNGs in charts/, README.txt lists every file)</li>"
         "<li><b>Photo gallery of run 2 on every test photo</b>: <a href='run2/gallery/gallery_run2.html'>run2/gallery/gallery_run2.html</a></li>"
         "<li><b>Final accuracy check, test data (v4 vs run 3)</b>: <a href='../v4_accuracy_check/test_data.html'>v4_accuracy_check/test_data.html</a></li>"
         "<li><b>Final accuracy check, real-world photos (4,364 independent field photos, balanced 50 per class; v4 vs run 3)</b>: "
         "<a href='../v4_accuracy_check/real_world.html'>v4_accuracy_check/real_world.html</a></li>"
         "<li><b>Run 3</b> (real-photo fine-tune, blended with v4): models/runs/disease_rw3_20261223-1749, bundles models/backend_bundle_rw3 and _rw3_strict. <b>Not used and not cleared</b>: half its field training photos are PlantWild (CC BY-NC-ND); v4 stays the app model.</li>"
         "<li><b>Logs</b>: ../../logs/ (README.txt inside explains each folder)</li>"
         "<li><b>Model folders</b>: v1 models/urban_agri_care_finetuned.keras; v2 models/runs/disease_20261213-2155; "
         "v3 models/runs/disease_20261214-0358; run 1 models/runs/disease_rw_20261221-1910; run 2 models/runs/disease_rw2; "
         "gate models/runs/gate_20261214-0855 (in the app); tried, not installed: models/runs/gate_rw_attempt1_fixed_threshold, "
         "models/runs/gate_rw_attempt2_not_installed</li>"
         "<li><b>App bundles</b>: models/backend_bundle_20261214-0929 (v3), backend_bundle_rw1, backend_bundle_rw2</li>"
         "<li><b>v3 backup of the app's model files</b>: ~/UrbanAgriCare_local/models_backup/20261221-2316_v3</li>"
         "<li><b>Dataset sources and download links</b>: raw_data/DATASET_SOURCES.md</li></ul>")

h.append("<h2 id='versions'>Version history</h2><table><tr><th>version</th><th>what it is</th><th>model</th><th>training data</th><th>date</th></tr>")
for v, name, path, data, date, _ in VERSIONS:
    h.append(f"<tr><td><b>{v}</b></td><td style='text-align:left'>{html.escape(name)}</td><td style='text-align:left'>{path}</td>"
             f"<td style='text-align:left'>{html.escape(data)}</td><td>{date}</td></tr>")
h.append("<tr><td><b>run3</b></td><td style='text-align:left'>Real-photo fine-tune 3 blended with v4 (NOT USED, NOT CLEARED: licence)</td>"
         "<td style='text-align:left'>models/runs/disease_rw3_20261223-1749</td><td style='text-align:left'>v4 + 3,980 real field photos, "
         "2,028 of them PlantWild (CC BY-NC-ND, evaluation only). Clean test 98.21% to 98.05%; little gain on sources it never saw. "
         "Results: v4_accuracy_check pages.</td><td>23 Dec 2026</td></tr>")
h.append("</table>")

h.append("<h2 id='summary'>Results: all versions, all test sets</h2>"
         "<p class='note'>Normal test set: 5,633 held-out photos of Datasets_v3. Phone-style: 2,029 test photos re-shot "
         "by software as a phone would (busy backgrounds, light, blur, JPEG). PlantDoc: 102 real field photos (tomato, "
         "potato, pepper only; small, so treat as rough). v1 knows 29 classes; its extra classes count as wrong.</p>")
h.append("<table><tr><th>version</th>" + "".join(f"<th>{l}<br>accuracy</th><th>macro F1</th>" for _, l in SETS)
         + "<th>top-3 (normal)</th><th>right crop (phone)</th></tr>")
best = {s: max((R[(v, s)]["acc"] for v, *_ in VERSIONS if R[(v, s)]), default=None) for s, _ in SETS}
for v, *_ in VERSIONS:
    cells = []
    for s, _ in SETS:
        r = R[(v, s)]
        if r:
            cells.append(f"<td class='{'best' if r['acc'] == best[s] else ''}'>{r['acc']:.2f}%</td><td>{r['macro_f1']:.3f}</td>")
        else:
            cells.append("<td colspan=2>could not be run</td>")
    rn, rp = R[(v, "normal_test")], R[(v, "phone_style")]
    h.append(f"<tr><td><b>{v}</b></td>{''.join(cells)}<td>{rn['top3']:.2f}%</td><td>{rp['right_crop']:.2f}%</td></tr>")
h.append("</table><div class='grid'>" + "".join(f"<img src='charts/{c}'>" for c in (
    "accuracy_by_test_set.png", "macro_f1_by_test_set.png", "per_crop_accuracy_normal_test.png", "per_crop_accuracy_phone_style.png")) + "</div>")

# 26-class table
h.append("<h2 id='classes'>The 26 classes: accuracy (recall) per version</h2>")
cls = [c["class"] for c in sorted(R[("run2", "normal_test")]["classes"], key=lambda c: c["class"])]
for s, l in SETS[:2]:
    h.append(f"<h3>{l}</h3><table><tr><th>class</th>" + "".join(f"<th>{v}</th>" for v, *_ in VERSIONS) + "<th>photos</th></tr>")
    for c in cls:
        row = []
        vals = {}
        for v, *_ in VERSIONS:
            r = R[(v, s)]
            x = next((x for x in r["classes"] if x["class"] == c), None) if r else None
            vals[v] = 100 * x["recall"] if x else None
        top = max(x for x in vals.values() if x is not None)
        for v, *_ in VERSIONS:
            row.append(f"<td class='{'best' if vals[v] == top else ''}'>{vals[v]:.1f}</td>" if vals[v] is not None else "<td>-</td>")
        n = next(x["photos"] for x in R[("run2", s)]["classes"] if x["class"] == c)
        h.append(f"<tr><td>{c}</td>{''.join(row)}<td>{n}</td></tr>")
    h.append("</table>")

# per version details
h.append("<h2 id='details'>Each version in detail</h2>")
for v, name, *_rest in VERSIONS:
    curve = CH / f"training_curves_{v}.png"
    h.append(f"<details><summary>{v}: {html.escape(name)}</summary>")
    h.append("<table><tr><th>test set</th><th>accuracy</th><th>top-3</th><th>macro P</th><th>macro R</th><th>macro F1</th>"
             "<th>weighted P</th><th>weighted R</th><th>weighted F1</th></tr>")
    for s, l in SETS:
        r = R[(v, s)]
        if r:
            h.append(f"<tr><td>{l}</td><td>{r['acc']:.2f}%</td><td>{r['top3']:.2f}%</td><td>{r['macro_p']:.3f}</td><td>{r['macro_r']:.3f}</td>"
                     f"<td>{r['macro_f1']:.3f}</td><td>{r['w_p']:.3f}</td><td>{r['w_r']:.3f}</td><td>{r['w_f1']:.3f}</td></tr>")
    h.append("</table>")
    h.append(f"<p><b>Training curves</b></p><img src='{rel(curve)}'>" if curve.exists() else "<p>No training curves for this version.</p>")
    h.append("<div class='grid'>")
    for s, l in SETS:
        d = report_dir(v, s)
        if d and (d / "test_confusion_matrix.png").exists():
            h.append(f"<div><b>Confusion matrix, {l}</b><a href='{rel(d / 'test_confusion_matrix.png')}'><img src='{rel(d / 'test_confusion_matrix.png')}'></a></div>")
    h.append("</div>")
    for s, l in SETS:
        r = R[(v, s)]
        if r:
            h.append(f"<details><summary>Full report, {l} (precision / recall / F1 per class, mix-ups)</summary><pre>{html.escape(r['text'])}</pre></details>")
    h.append("</details>")

# gate
gr = P / "models/runs/gate_rw_attempt2_not_installed/test_report.txt"
h.append("<h2 id='gate'>Leaf gate (\"is this a supported leaf?\")</h2>"
         "<p><b>Result: the app keeps the original gate (gate_20261214-0855, cut-off 0.6).</b> Two fine-tunes for phone photos "
         "were tried. Both turned away fewer phone-style crop leaves, but both let more non-leaves and other plants through "
         "than the do-no-harm limit (+0.5 pt) allows, so neither was installed. The three routes (crop leaf -> disease model, "
         "other plant -> Pl@ntNet, not a leaf -> \"not a leaf\") are unchanged.</p>")
h.append("<details open><summary>Gate attempt 2 (not installed): background-only photos added as not-a-leaf, cut-off picked "
         "on validation photos</summary>" + (f"<pre>{html.escape(gr.read_text())}</pre>" if gr.exists() else "") + "</details>")
for p in (P / "models/runs/gate_20261214-0855/test_report.txt",):
    h.append(f"<details><summary>Old gate's own test report</summary><pre>{html.escape(p.read_text())}</pre></details>")
a1 = P / "models/runs/gate_rw_attempt1_fixed_threshold/final_export/test_report.txt"
if a1.exists():
    h.append("<details><summary>Gate attempt 1 (not kept): fixed threshold 0.6, no background-only negatives</summary>"
             "<p>Cut phone-style false rejects to about 17-25% but let about 2% of non-leaves through (limit 0.7%), "
             "so no epoch was kept and it stayed identical to the old gate.</p>"
             f"<pre>{html.escape(a1.read_text())}</pre></details>")

# where photos end up in the app, old gate vs new gate
ROUTES = [("answer_right", "disease answer, right"), ("answer_wrong", "disease answer, wrong"), ("answer", "disease answer"),
          ("plantnet_by_gate", "Pl@ntNet (gate)"), ("plantnet_by_openset", "Pl@ntNet (open-set)"),
          ("not_leaf", "\"not a leaf\""), ("retake", "retake")]
SETN = {"supported_clean": "Crop leaves, normal test", "supported_phone_style": "Crop leaves, phone-style test",
        "other_plants": "Other plants (never trained on)", "objects": "Objects (gate test split)"}
rt = {k: json.loads((F / "app_checks" / f"routes_{k}_gate.json").read_text())
      for k in ("old", "new") if (F / "app_checks" / f"routes_{k}_gate.json").exists()}
if rt:
    h.append("<h3>Where photos end up in the app (backend's own code, run 2 disease model)</h3>"
             "<table><tr><th>photos</th><th>gate</th>" + "".join(f"<th>{l}</th>" for _, l in ROUTES) + "</tr>")
    for s, sn in SETN.items():
        for k, r in rt.items():
            d = r["sets"].get(s, {})
            h.append(f"<tr><td>{sn} ({d.get('photos', 0)})</td><td>{k} (cut-off {r['gate_threshold']})</td>"
                     + "".join(f"<td>{100 * d[c]:.2f}%</td>" if c in d else "<td></td>" for c, _ in ROUTES) + "</tr>")
    h.append("</table>")

# app check
h.append("<h2 id='app'>App check (whole backend: gate, open-set, answer policy)</h2>")
for name in ("app_check_rw2.txt", "app_check_rw2_gate.txt", "app_check_phone_old_gate.txt", "app_check_phone_new_gate.txt"):
    p = F / "app_checks" / name
    if p.exists():
        txt = "\n".join(l for l in p.read_text().splitlines() if "WARNING" not in l and "delegate" not in l)
        h.append(f"<details open><summary>{name}</summary><pre>{html.escape(txt)}</pre></details>")

pre = F / "preprocessing_test" / "report.txt"
h.append("<h2 id='pre'>Preprocessing test: does editing the photo first help?</h2>"
         "<p>Tested per crop on v3 and run 1: leaf crop, background removal, lighting fix and multi-view (TTA). "
         "Finding: retraining helped far more than any edit. Background removal and lighting fix hurt; leaf crop gives "
         "+1 to +2.5 pt for tomato/potato/pepper only; TTA barely changes run 1. The app keeps a retake request with tips "
         "instead of editing photos.</p>")
if pre.exists():
    h.append(f"<pre>{html.escape(pre.read_text())}</pre>")

h.append("<h2 id='gallery'>Photo galleries</h2><ul><li><a href='run2/gallery/gallery_run2.html'>Run 2 on every normal test photo</a> "
         "(true label, prediction, top-3; tick the box to see only the wrong ones)</li>")
for png in sorted((F / "run2" / "gallery").glob("*.png")):
    h.append(f"<li><a href='{rel(png)}'>{png.name}</a></li>")
h.append("</ul>")

logs = P / "logs"
h.append("<h2 id='logs'>Logs</h2>")
if logs.exists():
    h.append("<p>All training and test logs, by stage (paths relative to this page):</p>")
    for d in sorted(x for x in logs.iterdir() if x.is_dir()):
        items = sorted(d.iterdir())
        h.append(f"<details><summary>{d.name} ({len(items)} files)</summary><ul>"
                 + "".join(f"<li><a href='../../logs/{d.name}/{html.escape(x.name)}'>{html.escape(x.name)}</a></li>" for x in items)
                 + "</ul></details>")
else:
    h.append("<p>Logs are still in the project folder.</p>")
h.append("</main></body></html>")
(F / "index.html").write_text("\n".join(h), encoding="utf-8")

readme = ["FINAL_REPORTS: what each file is", "",
          "index.html                 the page with everything (open it in a browser)",
          "charts/                    every chart as a PNG, for the written report:",
          *[f"  {p.name}" for p in sorted(CH.glob("*.png"))],
          "<version>/<test set>/<model>/   evaluate.py output per version (v1 v2 v3 run1 run2) and test set",
          "  (normal_test, phone_style, plantdoc): test_report.txt, test_confusion_matrix.png / .csv",
          "run2/gallery/              photo gallery of run 2 on every test photo (gallery_run2.html) and picture sheets",
          "app_checks/                the backend's own evaluate_model.py results",
          "preprocessing_test/        the photo-editing test (report.txt, results.json)",
          "realworld_comparisons/     the v3-vs-run comparisons (report.txt per run) and per-class tables",
          "run_evaluations.sh         the commands that produced the per-version results",
          "*.log                      output of those commands"]
(F / "README.txt").write_text("\n".join(readme) + "\n")
print(f"Wrote {F / 'index.html'}")
