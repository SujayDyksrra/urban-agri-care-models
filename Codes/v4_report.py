"""Build the v4 accuracy check pages from the predictions written by v4_check.py.

    .venv/bin/python Codes/v4_report.py [--model-label "v4 (run 2)"] [--preds-dir ...] [--extra-preds run3=...]

Writes into evaluation_results/v4_accuracy_check/:
  test_data.html    Datasets_v3 clean test + phone-style test
  real_world.html   real photos: collected field photos (+ PlantDoc, reported separately)
  report.md, per_class.csv, confusion matrices (cm_*.png), thumbs/ (gallery thumbnails, not committed)
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

P = Path(__file__).resolve().parents[1]
D = P / "evaluation_results" / "v4_accuracy_check"
NAMES = json.loads((P / "models/runs/disease_rw2/class_names.json").read_text())
SHORT = {n: n.replace("Pepper__bell___", "Pepper ").replace("Tomato__Tomato_", "Tomato ").replace("Tomato__", "Tomato ")
         .replace("Tomato_", "Tomato ").replace("Potato___", "Potato ").replace("Chilli___", "Chilli ").replace("Chilli__", "Chilli ")
         .replace("_Two_spotted_spider_mite", "").replace("_", " ") for n in NAMES}
CROP = {n: ("Rice" if not any(n.startswith(c) for c in ("Chilli", "Pepper", "Potato", "Tomato")) else n.split("_")[0]) for n in NAMES}
APP_KEYS = [("answer_right", "answered, right"), ("answer_wrong", "answered, wrong"), ("retake", "retake"),
            ("plantnet_gate", "Pl@ntNet (gate)"), ("plantnet_openset", "Pl@ntNet (open-set)"), ("not_leaf", "\"not a leaf\"")]


def app_outcome(r):
    if r["app"] == "answer":
        return "answer_right" if r["app_label"] == r["class"] else "answer_wrong"
    return r["app"]


def metrics(rows):
    n = len(rows)
    if not n:
        return None
    y = [r["class"] for r in rows]
    p = [r["top3"][0] if r["top3"] else "" for r in rows]
    top3 = np.mean([r["class"] in r["top3"] for r in rows])
    per = {}
    for c in NAMES:
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        sup = y.count(c)
        pred = p.count(c)
        prec = tp / pred if pred else 0.0
        rec = tp / sup if sup else None
        f1 = 2 * prec * rec / (prec + rec) if sup and (prec + rec) else (0.0 if sup else None)
        app = Counter(app_outcome(r) for r in rows if r["class"] == c)
        per[c] = {"n": sup, "acc": rec, "precision": prec if sup else None, "f1": f1,
                  "app": {k: app.get(k, 0) / sup for k, _ in APP_KEYS} if sup else None}
    present = [c for c in NAMES if per[c]["n"]]
    app = Counter(app_outcome(r) for r in rows)
    answered = app["answer_right"] + app["answer_wrong"]
    return {"n": n, "acc": float(np.mean([a == b for a, b in zip(y, p)])), "top3": float(top3),
            "macro_f1": float(np.mean([per[c]["f1"] for c in present])), "classes": len(present), "per": per,
            "app": {k: app.get(k, 0) / n for k, _ in APP_KEYS},
            "answered": answered / n, "right_of_answered": app["answer_right"] / answered if answered else None}


def confusion_png(rows, fname, title):
    idx = {c: i for i, c in enumerate(NAMES)}
    m = np.zeros((len(NAMES), len(NAMES)))
    for r in rows:
        if r["top3"]:
            m[idx[r["class"]], idx[r["top3"][0]]] += 1
    keep = [i for i in range(len(NAMES)) if m[i].sum() > 0]
    mm = m[keep] / m[keep].sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(11, 0.32 * len(keep) + 2.5))
    ax.imshow(mm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_yticks(range(len(keep)), [f"{SHORT[NAMES[i]]} ({int(m[i].sum())})" for i in keep], fontsize=7)
    ax.set_xticks(range(len(NAMES)), [SHORT[c] for c in NAMES], rotation=90, fontsize=7)
    for a in range(len(keep)):
        for b in range(len(NAMES)):
            if mm[a, b] >= 0.05:
                ax.text(b, a, f"{100 * mm[a, b]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if mm[a, b] > 0.5 else "black")
    ax.set_xlabel("model's answer (top-1)")
    ax.set_ylabel("true class (photos)")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(D / fname, dpi=130)
    plt.close(fig)


def thumb(path, key):
    t = D / "thumbs" / f"{key}.jpg"
    if not t.exists():
        t.parent.mkdir(exist_ok=True)
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail((150, 150))
                im.save(t, quality=80)
        except Exception:
            return None
    return f"thumbs/{t.name}"


def gallery(rows, setname, k=24, show_source=False):
    rng = random.Random(3)
    right = [r for r in rows if r["top3"] and r["top3"][0] == r["class"]]
    wrong = [r for r in rows if r["top3"] and r["top3"][0] != r["class"]]
    out = []
    for title, sel in (("Right", rng.sample(right, min(k, len(right)))), ("Wrong", rng.sample(wrong, min(k, len(wrong))))):
        out.append(f"<h4>{title} (random {len(sel)} of {len(right) if title == 'Right' else len(wrong)})</h4><div class='gal'>")
        for i, r in enumerate(sel):
            src = thumb(r["path"], f"{setname}_{title}_{i}")
            if not src:
                continue
            cap = (f"<b>true</b> {html.escape(SHORT[r['class']])}<br><b>model</b> {html.escape(SHORT.get(r['top3'][0], r['top3'][0]))} "
                   f"{100 * r['top3_conf'][0]:.0f}%<br><b>app</b> {APP_LABEL[app_outcome(r)]}")
            if show_source and r.get("source_page"):
                cap += f"<br><a href='{html.escape(r['source_page'])}'>{html.escape(r.get('source', 'source'))}</a> · {html.escape(r.get('licence', ''))}"
            out.append(f"<figure><img src='{src}'><figcaption>{cap}</figcaption></figure>")
        out.append("</div>")
    return "\n".join(out)


APP_LABEL = dict(APP_KEYS)
CSS = """body{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#1f2328}main{max-width:1200px;margin:auto;padding:24px}
h2{margin-top:34px;border-bottom:2px solid #dde;padding-bottom:4px}table{border-collapse:collapse;background:#fff;margin:8px 0 16px;font-size:12.5px}
td,th{border:1px solid #dde;padding:3px 7px;text-align:right}th{background:#eef1f5}td:first-child,th:first-child{text-align:left}
.low{background:#fdecea}.ok{background:#e3f5e9}.note{color:#555;font-size:13px}img{max-width:100%}
.gal{display:flex;flex-wrap:wrap;gap:8px}.gal figure{margin:0;width:150px;font-size:10.5px;background:#fff;border:1px solid #dde;padding:3px}
.gal img{width:150px;height:150px;object-fit:cover}.big{font-size:15px}"""


def pct(x):
    return "" if x is None else f"{100 * x:.1f}%"


def summary_table(sets):
    h = ["<table><tr><th>photo set</th><th>photos</th><th>classes</th><th>model alone: top-1</th><th>top-3</th><th>macro F1</th>"
         "<th>app: answered</th><th>right of answered</th><th>answered wrong (of all)</th><th>retake</th><th>Pl@ntNet</th><th>\"not a leaf\"</th></tr>"]
    for name, m in sets:
        if not m:
            continue
        a = m["app"]
        h.append(f"<tr><td>{name}</td><td>{m['n']}</td><td>{m['classes']}</td><td><b>{pct(m['acc'])}</b></td><td>{pct(m['top3'])}</td>"
                 f"<td>{m['macro_f1']:.3f}</td><td>{pct(m['answered'])}</td><td>{pct(m['right_of_answered'])}</td><td>{pct(a['answer_wrong'])}</td>"
                 f"<td>{pct(a['retake'])}</td><td>{pct(a['plantnet_gate'] + a['plantnet_openset'])}</td><td>{pct(a['not_leaf'])}</td></tr>")
    h.append("</table>")
    return "\n".join(h)


def class_table(cols):
    """cols: list of (label, metrics)."""
    h = ["<table><tr><th>class</th><th>crop</th>" + "".join(f"<th>{l}<br>n</th><th>{l}<br>model acc</th><th>{l}<br>F1</th><th>{l}<br>app right</th><th>{l}<br>app wrong</th>" for l, _ in cols) + "</tr>"]
    for c in NAMES:
        cells = []
        for _, m in cols:
            pc = m["per"][c]
            if not pc["n"]:
                cells.append("<td>0</td><td colspan=4 class='low'>no photos</td>")
                continue
            cls = "low" if pc["acc"] < 0.5 else ("ok" if pc["acc"] >= 0.8 else "")
            cells.append(f"<td>{pc['n']}</td><td class='{cls}'>{pct(pc['acc'])}</td><td>{pc['f1']:.2f}</td>"
                         f"<td>{pct(pc['app']['answer_right'])}</td><td>{pct(pc['app']['answer_wrong'])}</td>")
        h.append(f"<tr><td>{html.escape(SHORT[c])}</td><td>{CROP[c]}</td>{''.join(cells)}</tr>")
    h.append("</table>")
    return "\n".join(h)


METHODS = [("alone", "model alone (26 classes)"), ("plant", "plant given (3 views)"),
           ("plant_head", "plant given + earlier field head (tomato, pepper; 22 Dec, superseded)")]
F = D / "features"


def ev(setname, tag):
    f = F / f"{setname}_{tag}_eval.json"
    return json.loads(f.read_text()) if f.exists() else None


def models_present(tags, setname):
    return [(t, l, ev(setname, t)) for t, l in tags if ev(setname, t)]


def method_table(setname, tags, caption):
    ms = models_present(tags, setname)
    if not ms:
        return ""
    h = [f"<table><tr><th>{caption}</th>" + "".join(f"<th>{l}<br>top-1</th><th>{l}<br>balanced</th><th>{l}<br>top-3</th>" for _, l, _ in ms) + "</tr>"]
    for k, lab in METHODS:
        h.append(f"<tr><td>{lab}</td>" + "".join(
            f"<td><b>{pct(e['methods'][k]['top1'])}</b></td><td>{pct(e['methods'][k]['macro_top1'])}</td><td>{pct(e['methods'][k]['top3'])}</td>"
            for _, _, e in ms) + "</tr>")
    h.append(f"<tr><td>photos</td>" + "".join(f"<td colspan=3>{e['n']}</td>" for _, _, e in ms) + "</tr></table>")
    return "\n".join(h)


def crop_table(setname, tags):
    ms = models_present(tags, setname)
    if not ms:
        return ""
    crops = sorted(ms[0][2]["by_crop"])
    h = ["<table><tr><th>crop</th><th>photos</th>" + "".join(f"<th>{l}<br>alone</th><th>{l}<br>plant given</th><th>{l}<br>app (+head)</th>" for _, l, _ in ms) + "</tr>"]
    for c in crops:
        h.append(f"<tr><td>{html.escape(c.replace(',_', ' '))}</td><td>{ms[0][2]['by_crop'][c]['n']}</td>" + "".join(
            f"<td>{pct(e['by_crop'][c]['alone'])}</td><td>{pct(e['by_crop'][c]['plant'])}</td><td><b>{pct(e['by_crop'][c]['plant_head'])}</b></td>"
            for _, _, e in ms) + "</tr>")
    h.append("</table>")
    return "\n".join(h)


def class_method_table(setname, tags, only_crops=None):
    ms = models_present(tags, setname)
    if not ms:
        return ""
    h = ["<table><tr><th>class</th><th>photos</th>" + "".join(f"<th>{l}<br>alone</th><th>{l}<br>alone top-3</th><th>{l}<br>plant given</th><th>{l}<br>app (+head)</th>" for _, l, _ in ms) + "</tr>"]
    for c in NAMES:
        if only_crops and CROP[c] not in only_crops:
            continue
        pcs = [e["per_class"].get(c) for _, _, e in ms]
        if not pcs[0]:
            h.append(f"<tr><td>{html.escape(SHORT[c])}</td><td class='low'>0</td>" + "<td colspan=4></td>" * len(ms) + "</tr>")
            continue
        cells = []
        for pc in pcs:
            v = pc["plant_head"]
            cells.append(f"<td>{pct(pc['alone'])}</td><td>{pct(pc['alone_top3'])}</td><td>{pct(pc['plant'])}</td>"
                         f"<td class='{'low' if v < 0.4 else ('ok' if v >= 0.7 else '')}'><b>{pct(v)}</b></td>")
        h.append(f"<tr><td>{html.escape(SHORT[c])}</td><td class='{'low' if pcs[0]['n'] < 20 else ''}'>{pcs[0]['n']}</td>{''.join(cells)}</tr>")
    h.append("</table>")
    return "\n".join(h)


def current_app_section(sets=("clean_test", "phone_style_test", "field_test", "field_test_addon_unseen")):
    """Model alone vs the app with its field add-on, plant known (features/app_now_eval.json from Codes/app_now_eval.py)."""
    f = F / "app_now_eval.json"
    if not f.exists():
        return ""
    S = json.loads(f.read_text())["sets"]
    names = {"clean_test": "Clean test", "phone_style_test": "Phone-style test",
             "field_test": "Real photos, all 4,364 (add-on trained on 11 of these 17 sources)",
             "field_test_addon_unseen": "Real photos the add-on never saw (1,955; PlantWild, Bangladesh tomato, 4 small sources)"}
    h = ["<h2>Current app (Dec 23): v4 + plant-first + field add-on</h2><p class='note'>What the app does now with the plant known: "
         "v4 (3 views averaged, only that plant's classes) plus field_head.npz, the app's extra layers on v4's features (disease layer "
         "for tomato, potato and bell pepper; healthy-or-not layer; field-photo layer). Recomputed here with copies of the app's current "
         "field_head.py and field_head.npz (Codes/app_now_eval.py). The 'field head' columns further down are an earlier version of the "
         "add-on (tomato and pepper only) and are kept as history.</p><table><tr><th>photos</th><th>n</th><th>model alone</th><th>app</th>"
         "<th>balanced, alone</th><th>balanced, app</th><th>healthy right, alone</th><th>healthy right, app</th>"
         "<th>diseased called healthy, alone</th><th>diseased called healthy, app</th></tr>"]
    for s in sets:
        r = S[s]
        dz = r["kind|diseased"]
        h.append(f"<tr><td>{names[s]}</td><td>{r['all']['n']}</td><td>{r['all']['alone_pct']:.1f}%</td><td><b>{r['all']['app_pct']:.1f}%</b></td>"
                 f"<td>{r['balanced']['alone_pct']:.1f}%</td><td><b>{r['balanced']['app_pct']:.1f}%</b></td>"
                 f"<td>{r['kind|healthy']['alone_pct']:.1f}%</td><td><b>{r['kind|healthy']['app_pct']:.1f}%</b></td>"
                 f"<td>{100 * dz['alone_called_healthy'] / dz['n']:.1f}%</td><td><b>{100 * dz['app_called_healthy'] / dz['n']:.1f}%</b></td></tr>")
    h.append("</table><table><tr><th>crop (plant known)</th>" + "".join(f"<th>{names[s].split(' (')[0]}<br>alone → app</th>" for s in sets) + "</tr>")
    for c in ("Chilli", "Pepper,_bell", "Potato", "Rice", "Tomato"):
        h.append(f"<tr><td>{c.replace(',_', ' ')}</td>" + "".join(
            (f"<td>{S[s][f'crop|{c}']['alone_pct']:.1f}% → <b>{S[s][f'crop|{c}']['app_pct']:.1f}%</b> (n={S[s][f'crop|{c}']['n']})</td>"
             if f"crop|{c}" in S[s] else "<td>–</td>") for s in sets) + "</tr>")
    h.append("</table><p class='note'>Caveat: the add-on was trained on 11 of the 17 real-photo sources, so the 'all 4,364' row flatters it; the "
             "'never saw' row is the independent one (its chilli has only 27 photos). The app task's leave-one-source-out figure on all 4,364 is "
             "51.5% right, healthy right 83.5%, diseased called healthy 13% (backend/README.md). The add-on's mixing settings were chosen on "
             "these real photos.</p>")
    return "\n".join(h)


def healthy_table(tags, prefix="healthy_field_test"):
    rows = [(t, l, json.loads((F / f"{prefix}_{t}.json").read_text())) for t, l in tags if (F / f"{prefix}_{t}.json").exists()]
    if not rows:
        return ""
    crops = sorted(rows[0][2])
    h = ["<table><tr><th>crop</th><th>healthy / diseased photos</th>" + "".join(
        f"<th>{l}<br>healthy called diseased<br>(alone)</th><th>{l}<br>healthy called diseased<br>(plant given)</th>"
        f"<th>{l}<br>diseased called healthy<br>(plant given)</th>" for _, l, _ in rows) + "</tr>"]
    for c in crops:
        r0 = rows[0][2][c]
        h.append(f"<tr><td>{html.escape(c.replace(',_', ' '))}</td><td>{r0['healthy_photos']} / {r0['diseased_photos']}</td>" + "".join(
            f"<td>{pct(r[c]['alone']['healthy_called_diseased'])}</td><td><b>{pct(r[c]['plant']['healthy_called_diseased'])}</b></td>"
            f"<td>{pct(r[c]['plant']['diseased_called_healthy'])}</td>" for _, _, r in rows) + "</tr>")
    h.append("</table>")
    t0, l0, r0 = rows[-1]
    h.append(f"<p class='note'>Threshold option ({l0}, plant given): answer a disease only if its probability is at least "
             "(1 + margin) times the healthy one. Each cell: healthy called diseased / diseased called healthy.</p><table><tr><th>crop</th>"
             + "".join(f"<th>margin {m}</th>" for m in ("0.0", "0.25", "0.5", "1.0", "2.0", "4.0")) + "</tr>")
    for c in crops:
        h.append(f"<tr><td>{html.escape(c.replace(',_', ' '))}</td>" + "".join(
            f"<td>{pct(r0[c][f'plant_margin_{m}']['healthy_called_diseased'])} / {pct(r0[c][f'plant_margin_{m}']['diseased_called_healthy'])}</td>"
            for m in ("0.0", "0.25", "0.5", "1.0", "2.0", "4.0")) + "</tr>")
    h.append("</table>")
    return "\n".join(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-label", default="v4 (run 2, the app's model)")
    ap.add_argument("--note-file", default=None, help="HTML snippet shown under the title of both pages")
    ap.add_argument("--compare", nargs="*", default=["v4=v4"], help="tag=label for features/<set>_<tag>_eval.json")
    a = ap.parse_args()
    tags = [tuple(x.split("=", 1)) for x in a.compare]
    pr = lambda n: json.loads((D / "preds" / f"{n}.json").read_text()) if (D / "preds" / f"{n}.json").exists() else []  # noqa: E731
    clean, phone, plantdoc, field = pr("clean_test"), pr("phone_style_test"), pr("plantdoc_all"), pr("field_test")
    leak = json.loads((D / "leakage_testsets.json").read_text())
    dup = {p for p, q, d in leak["sets"]["clean_test"]["near_pairs"] if d <= 4} | {p for p, q in leak["sets"]["clean_test"]["exact_pairs"]}
    clean_dedup = [r for r in clean if r["path"] not in dup]
    M = {"clean": metrics(clean), "clean_dedup": metrics(clean_dedup), "phone": metrics(phone),
         "plantdoc": metrics(plantdoc), "field": metrics(field)}
    by_src = defaultdict(list)
    for r in field:
        by_src[r.get("source", "?")].append(r)

    # ---- test_data.html
    confusion_png(clean, "cm_clean_test.png", f"{a.model_label}: normal test set ({len(clean)} photos), % of each row")
    confusion_png(phone, "cm_phone_style.png", f"{a.model_label}: phone-style test ({len(phone)} photos), % of each row")
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>v4 accuracy: test data</title><style>{CSS}</style></head><body><main>",
         f"<h1>Accuracy on the test data: {a.model_label}</h1>", (Path(a.note_file).read_text() if a.note_file else ""), current_app_section(("clean_test", "phone_style_test")),
         "<p class='note'>Photos the model never trained on, from the same datasets it trained on (Datasets_v3 test split), plus the "
         "same test photos re-shot by software the way a phone camera would (busy backgrounds, light, blur, JPEG). <b>Model alone</b> = "
         "the 26-class model's own answer. <b>App</b> = what the app does with the photo (leaf gate, open-set check, confidence rule): "
         "answer it, ask for a retake, send it to Pl@ntNet, or say \"not a leaf\". Real-world photos are on the other page: "
         "<a href='real_world.html'>real_world.html</a>.</p>",
         summary_table([("Normal test set (all)", M["clean"]),
                        (f"Normal test set without the {len(clean) - len(clean_dedup)} near-copies of training photos", M["clean_dedup"]),
                        ("Phone-style test", M["phone"])]),
         "<p class='note'>Near-copies: a leakage check found test photos that are the same picture as a training photo (resized or "
         "recoloured; pHash within 4 bits, checked by eye). They come mostly from the chilli source datasets, which contain duplicates. "
         "The second row leaves them out and is the fairer number.</p>",
         "<h2>Model comparison, scored the way the app answers</h2><p class='note'>Plant given = the user picks the plant "
         "(the app asks), so only that plant's classes compete; the app averages 3 views of the photo (as-is, mirrored, centre crop). "
         "+ head = an earlier version of the app's field layer (tomato and bell pepper only, 22 Dec); the current add-on is in the section above. Balanced = mean of the per-class accuracies.</p>",
         method_table("clean_test", tags, "normal test set"), method_table("phone_style_test", tags, "phone-style test"),
         "<h2>All 26 classes</h2>", class_table([("normal", M["clean"]), ("phone-style", M["phone"])]),
         "<h3>Per class, app-style (normal test)</h3>", class_method_table("clean_test", tags),
         "<h3>Per class, app-style (phone-style test)</h3>", class_method_table("phone_style_test", tags),
         "<h2>Confusion matrices</h2><p class='note'>Rows: true class. Numbers: % of that class's photos given each answer.</p>",
         "<img src='cm_clean_test.png'><img src='cm_phone_style.png'>",
         "<h2>Sample of right and wrong answers: normal test set</h2>", gallery(clean, "clean"),
         "<h2>Sample of right and wrong answers: phone-style test</h2>", gallery(phone, "phone"),
         "</main></body></html>"]
    (D / "test_data.html").write_text("\n".join(h), encoding="utf-8")

    # ---- real_world.html
    if field:
        confusion_png(field, "cm_field.png", f"{a.model_label}: real field photos ({len(field)}), % of each row")
    if plantdoc:
        confusion_png(plantdoc, "cm_plantdoc.png", f"{a.model_label}: PlantDoc photos ({len(plantdoc)}), % of each row")
    man = [r for r in csv.DictReader(open(D / "field_manifest.csv", encoding="utf-8"))] if (D / "field_manifest.csv").exists() else []
    srcs = Counter((r["source"], r["source_page"], r["licence"], r["credit"]) for r in man)
    cover = {c: M["field"]["per"][c]["n"] if M["field"] else 0 for c in NAMES}
    notes = json.loads((D / "coverage_notes.json").read_text()) if (D / "coverage_notes.json").exists() else {}
    h = [f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>v4 accuracy: real world</title><style>{CSS}</style></head><body><main>",
         f"<h1>Accuracy on real-world photos: {a.model_label}</h1>", (Path(a.note_file).read_text() if a.note_file else ""), current_app_section(),
         "<p class='note'>Real photos taken in fields, gardens and greenhouses by other people, from published datasets with an open "
         "licence (sources below, each photo's source in <code>field_manifest.csv</code>). None of these photos was used for training; "
         "any photo that is the same as, or a near copy of, a training or validation photo was removed (leakage section). "
         "Test-data results are on the other page: <a href='test_data.html'>test_data.html</a>.</p>",
         "<h2>Headline: balanced real-photo test (50 per class)</h2><p class='big'>Up to 50 real photos per class, chosen at random "
         "(seed 42) and spread evenly across sources (balanced_50_v2.csv; the first version, balanced_50.csv, came before the Bangladesh tomato photos were added). Four classes have fewer real photos in existence in open "
         "sources we could use: they keep all of them (true count shown), nothing is padded or copied. Every model is scored on "
         "exactly the same photos.</p>",
         method_table("balanced50v2", tags, "balanced 50/class"),
         "<h3>By crop (balanced set)</h3>", crop_table("balanced50v2", tags),
         "<h3>Rice and chilli on real field photos (balanced set)</h3><p class='note'>No disease layer for these crops; the current app adds only its healthy and field-photo layers (see Current app section).</p>",
         class_method_table("balanced50v2", tags, only_crops=("Rice", "Chilli")),
         "<h3>All 26 classes (balanced set)</h3>", class_method_table("balanced50v2", tags),
         "<h2>Healthy leaves called diseased (and the reverse), all real photos</h2>", healthy_table(tags),
         ("<h2>Held-out sources only (sources run 3 never trained on)</h2><p class='note'>Run 3 was fine-tuned on photos from "
          "plantwild, hf_tomato_westjava, mendeley_bd_tomato, hf_chilli_chilcv, hf_potato_peru and hf_rice_bd (different photos and "
          "shooting sessions from the test photos, but the same sources). This section keeps only the " +
          str(sum(1 for _ in open(D / "heldout_sources.csv")) - 1) + " test photos from the other sources (list: heldout_sources.csv), "
          "which is the fairer check of whether run 3 learnt real-photo appearance in general or only those sources' look. "
          "No field head here: model alone and plant given only. Pepper has no held-out photos.</p>"
          + method_table("heldout", tags, "held-out sources") + "<h3>By crop (held-out sources)</h3>" + crop_table("heldout", tags)
          + "<h3>Healthy leaves called diseased (held-out sources)</h3>" + healthy_table(tags, "healthy_heldout")
          + "<h3>All classes (held-out sources)</h3>" + class_method_table("heldout", tags)) if (F / "heldout_v4_eval.json").exists() else "",
         "<h2>Full real-world set (all " + str(len(field)) + " photos)</h2>",
         method_table("field_test", tags, "all field photos"), crop_table("field_test", tags),
         "<h3>All 26 classes (full set)</h3>", class_method_table("field_test", tags),
         "<h3>Automatic flow (no plant picked), v4</h3>",
         summary_table([("Real field photos (collected)", M["field"])]
                       + [(f"&nbsp;&nbsp;from {html.escape(s)}", metrics(rs)) for s, rs in sorted(by_src.items())]
                       + [("PlantDoc, all photos (train + test; web field photos)", M["plantdoc"])]),
         "<p class='note'><b>PlantDoc</b>: the app's new \"field head\" (used when the user picks tomato, potato or bell pepper) was trained on "
         "PlantDoc photos, so PlantDoc is not an independent test of the finished app. It is shown for the disease model alone only. "
         "The collected field photos contain no PlantDoc photos (hash-checked).</p>",
         "<h2>All 26 classes on real field photos</h2>", class_table([("field", M["field"])]) if M["field"] else "",
         "<h2>Coverage: real photos per class</h2><table><tr><th>class</th><th>real field photos</th><th>note</th></tr>"]
    for c in NAMES:
        n = cover[c]
        h.append(f"<tr><td>{html.escape(SHORT[c])}</td><td class='{'low' if n < 20 else ''}'>{n}</td><td style='text-align:left'>{html.escape(notes.get(c, ''))}</td></tr>")
    h.append("</table>")
    h.append("<h2>Confusion matrices</h2>" + ("<img src='cm_field.png'>" if field else "") + ("<img src='cm_plantdoc.png'>" if plantdoc else ""))
    h.append("<h2>Sources and licences</h2><table><tr><th>source</th><th>photos used</th><th>licence</th><th>credit</th></tr>")
    for (s, page, lic, cred), n in sorted(srcs.items()):
        h.append(f"<tr><td><a href='{html.escape(page)}'>{html.escape(s)}</a></td><td>{n}</td><td>{html.escape(lic)}</td><td style='text-align:left'>{html.escape(cred)}</td></tr>")
    h.append("</table>")
    lk = (D / "leakage_field.json")
    if lk.exists():
        L = json.loads(lk.read_text())
        h.append("<h2>Leakage check</h2><pre>" + html.escape(json.dumps({k: {kk: v[kk] for kk in ("photos", "exact", "near")} for k, v in L["sets"].items()}, indent=1))
                 + "</pre><p class='note'>Every collected photo was compared with all " + str(L["reference_photos"]) + " training and validation "
                 "photos (md5 for exact copies, perceptual hash within " + str(L["near_bits"]) + " bits for near copies); matches were dropped "
                 "before scoring (field_dropped.csv).</p>")
    h.append("<h2>Sample of right and wrong answers (real field photos)</h2>" + gallery(field, "field", show_source=True))
    h.append("</main></body></html>")
    (D / "real_world.html").write_text("\n".join(h), encoding="utf-8")

    # ---- per_class.csv + report.md
    with open(D / "per_class.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "crop"] + [f"{s}_{k}" for s in ("clean", "clean_dedup", "phone", "field", "plantdoc") for k in ("n", "acc", "f1", "app_right", "app_wrong")])
        for c in NAMES:
            row = [c, CROP[c]]
            for s in ("clean", "clean_dedup", "phone", "field", "plantdoc"):
                pc = M[s]["per"][c] if M[s] else {"n": 0}
                row += [pc["n"], *(("", "", "", "") if not pc["n"] else (round(pc["acc"], 4), round(pc["f1"], 4), round(pc["app"]["answer_right"], 4), round(pc["app"]["answer_wrong"], 4)))]
            w.writerow(row)
    lines = [f"# Accuracy check: {a.model_label}", "", "| photo set | photos | model top-1 | top-3 | macro F1 | app answered | right of answered | wrong (of all) |", "|---|---|---|---|---|---|---|---|"]
    for name, k in (("Normal test", "clean"), ("Normal test without near-copies", "clean_dedup"), ("Phone-style test", "phone"),
                    ("Real field photos", "field"), ("PlantDoc (all; model alone; app field head trained on it)", "plantdoc")):
        m = M[k]
        if m:
            lines.append(f"| {name} | {m['n']} | {pct(m['acc'])} | {pct(m['top3'])} | {m['macro_f1']:.3f} | {pct(m['answered'])} | {pct(m['right_of_answered'])} | {pct(m['app']['answer_wrong'])} |")
    lines += ["", "Per class: per_class.csv. Pages: test_data.html, real_world.html."]
    (D / "report.md").write_text("\n".join(lines) + "\n")
    (D / "summary.json").write_text(json.dumps({k: {kk: v for kk, v in m.items() if kk != "per"} for k, m in M.items() if m}, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
