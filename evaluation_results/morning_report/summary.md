# Urban Agri-Care models: results

All scores are on the TEST photos, which were never used for training or for choosing the model.
Validation photos decided when training stopped. Nothing has been put into the app yet.

## Disease model

Run folder: `models/runs/disease_20261213-2155`

| | Old model | New model |
|---|---:|---:|
| Accuracy (top-1) | 48.33% | 96.95% |
| Top-3 accuracy | 78.84% | 99.74% |
| Macro F1 | 0.4061 | 0.9344 |
| Healthy vs diseased | 72.86% | 99.54% |
| Right crop | 79.47% | 99.76% |
| Chilli accuracy | 43.71% | 98.38% |
| Pepper accuracy | 63.61% | 98.92% |
| Potato accuracy | 54.83% | 99.72% |
| Rice accuracy | 57.69% | 86.15% |
| Tomato accuracy | 47.17% | 96.04% |

Test photos: 4550. The old model was trained on different (leaky) splits and knows 29 classes; both are scored on the same new test photos.

Per class (new model, worst recall first):

| Class | Precision | Recall | F1 | Test photos |
|---|---:|---:|---:|---:|
| Bacterial Leaf Blight | 0.800 | 0.615 | 0.696 | 13 |
| Leaf scald | 0.800 | 0.727 | 0.762 | 11 |
| Brown Spot | 0.889 | 0.762 | 0.821 | 21 |
| Leaf Blast | 0.550 | 0.786 | 0.647 | 14 |
| Tomato_Early_blight | 0.992 | 0.867 | 0.925 | 150 |
| Tomato_Spider_mites_Two_spotted_spider_mite | 0.963 | 0.940 | 0.952 | 251 |
| Tomato_Leaf_Mold | 0.965 | 0.951 | 0.958 | 143 |
| Sheath Blight | 0.953 | 0.953 | 0.953 | 43 |
| Tomato_Bacterial_spot | 0.968 | 0.956 | 0.962 | 319 |
| Tomato_Septoria_leaf_spot | 0.973 | 0.959 | 0.966 | 266 |
| Tomato__Target_Spot | 0.854 | 0.967 | 0.907 | 211 |
| Tomato_Late_blight | 0.965 | 0.968 | 0.967 | 285 |
| Chilli__Anthracnos | 0.969 | 0.969 | 0.969 | 97 |
| Chilli__Leaf_Spot | 0.985 | 0.976 | 0.981 | 335 |
| Tomato__Tomato_YellowLeaf__Curl_Virus | 1.000 | 0.977 | 0.988 | 481 |
| Pepper__bell___Bacterial_spot | 0.993 | 0.980 | 0.987 | 150 |
| Chilli__Leaf_Curl_Virus | 0.975 | 0.981 | 0.978 | 319 |
| Tomato__Tomato_mosaic_virus | 0.948 | 0.982 | 0.965 | 56 |
| Chilli___healthy | 0.986 | 0.986 | 0.986 | 287 |
| Potato___Late_blight | 0.961 | 0.993 | 0.977 | 150 |
| Pepper__bell___healthy | 0.991 | 0.995 | 0.993 | 222 |
| Tomato_healthy | 0.956 | 1.000 | 0.977 | 238 |
| Healthy Rice Leaf | 0.966 | 1.000 | 0.982 | 28 |
| Potato___Early_blight | 0.993 | 1.000 | 0.997 | 150 |
| Chilli__Veinal_Mottle_Virus | 1.000 | 1.000 | 1.000 | 257 |
| Potato___healthy | 1.000 | 1.000 | 1.000 | 53 |

Most common mix-ups (true -> predicted):

- 10 x Tomato_Spider_mites_Two_spotted_spider_mite -> Tomato__Target_Spot
- 9 x Tomato_Septoria_leaf_spot -> Tomato__Target_Spot
- 7 x Tomato_Early_blight -> Tomato__Target_Spot
- 7 x Tomato__Tomato_YellowLeaf__Curl_Virus -> Tomato_Bacterial_spot
- 6 x Chilli__Leaf_Spot -> Chilli__Leaf_Curl_Virus
- 6 x Tomato_Bacterial_spot -> Tomato__Target_Spot
- 5 x Tomato_Late_blight -> Potato___Late_blight
- 5 x Tomato__Target_Spot -> Tomato_healthy
- 4 x Chilli__Leaf_Curl_Virus -> Chilli__Leaf_Spot
- 4 x Brown Spot -> Leaf Blast

## Crop model

Run folder: `models/runs/crop_20261214-0124`

| | Old model | New model |
|---|---:|---:|
| Accuracy (top-1) | 72.46% | 99.47% |
| Top-3 accuracy | 92.22% | 100.00% |
| Macro F1 | 0.6257 | 0.9918 |
| Chilli accuracy | 34.36% | 99.46% |
| Pepper accuracy | 54.30% | 100.00% |
| Potato accuracy | 33.99% | 96.88% |
| Rice accuracy | 100.00% | 100.00% |
| Tomato accuracy | 100.00% | 99.75% |

Test photos: 4550. The old model was trained on different (leaky) splits and knows 29 classes; both are scored on the same new test photos.

Per class (new model, worst recall first):

| Class | Precision | Recall | F1 | Test photos |
|---|---:|---:|---:|---:|
| Potato | 0.983 | 0.969 | 0.976 | 353 |
| Chilli | 1.000 | 0.995 | 0.997 | 1295 |
| Tomato | 0.996 | 0.998 | 0.997 | 2400 |
| Pepper | 0.979 | 1.000 | 0.989 | 372 |
| Rice | 1.000 | 1.000 | 1.000 | 130 |

Most common mix-ups (true -> predicted):

- 10 x Potato -> Tomato
- 4 x Chilli -> Pepper
- 3 x Chilli -> Potato
- 3 x Tomato -> Pepper
- 3 x Tomato -> Potato
- 1 x Potato -> Pepper

## Not-a-leaf / unsupported-leaf gate

```
Gate model: /Users/sujaydyksrra/Desktop/Workshop-2-AI-Models/models/runs/gate_20261214-0324/gate_classifier.tflite
Test photos: 759 supported_leaf, 1145 not_leaf, 321 other_plant_leaf (91 non-leaf categories)

Threshold on P(not a supported leaf), picked on validation (<= 1% of supported leaves rejected): 0.40
  test accuracy (supported or not): 99.33%
  false accept rate:  0.34%  (unsupported photos let through as a supported leaf)
    of which not_leaf: 0.26%
    of which other_plant_leaf: 0.62%
  false reject rate:  1.32%  (supported leaves turned away)

At the plain 0.5 threshold: accuracy 99.51%, false accept 0.34%, false reject 0.79%

Per class (top-1 label):
  supported_leaf     99.21% of its test photos labelled correctly
  not_leaf           99.56% of its test photos labelled correctly
  other_plant_leaf   99.38% of its test photos labelled correctly
```

## Unsupported-leaf check on the disease model's features (open set)

```
Model: models/runs/disease_20261213-2155
Accept zone per class: 95% of validation photos

Supported test photos (4550): 5.52% wrongly flagged as 'not supported'
  accuracy of the photos it accepts: 97.32% (all photos: 96.95%)
Unseen photos in /Users/sujaydyksrra/UrbanAgriCare_local/other_leaves_heldout (900): 64.00% correctly flagged as 'not supported'
Unseen photos in /Users/sujaydyksrra/UrbanAgriCare_local/negatives (3000): 92.47% correctly flagged as 'not supported'

Other accept zones (test leaves wrongly flagged / unseen photos correctly flagged):
  keep 0.950: 5.52% / other_leaves_heldout 64.00%, negatives 92.47%
  keep 0.980: 2.84% / other_leaves_heldout 45.33%, negatives 81.13%
  keep 0.990: 1.65% / other_leaves_heldout 33.11%, negatives 74.83%
  keep 0.995: 0.99% / other_leaves_heldout 26.89%, negatives 69.40%
```

## 'Not sure, retake the photo' confidence threshold (chosen on validation)

```
Model: models/runs/disease_20261213-2155/disease_classifier.tflite
Validation photos: 4551, overall accuracy 97.17%

threshold acc above  share below (not sure)
     0.00    97.17%                   0.00%
     0.05    97.17%                   0.00%
     0.10    97.17%                   0.00%
     0.15    97.21%                   0.04%
     0.20    97.27%                   0.15%
     0.25    97.42%                   0.42%
     0.30    97.58%                   0.94%
     0.35    97.77%                   1.56%
     0.40    98.11%                   2.57%
     0.45    98.40%                   3.76%
     0.50    98.70%                   5.41%
     0.55    98.96%                   6.99%
     0.60    99.20%                   8.99%
     0.65    99.38%                  11.43%
     0.70    99.48%                  14.72%
     0.75    99.73%                  19.20%
     0.80    99.85%                  25.80%
     0.85    99.93%                  36.96%
     0.90   100.00%                  57.26%
     0.95   100.00%                  85.98%

Suggested threshold: 0.00: predictions at or above it are 97.17% correct; 0.00% of validation photos fall below it ("Not sure, retake the photo").
```

## Proposed app behaviour (not built into the app yet)

1. Gate says the photo is not a leaf -> "This isn't a plant leaf. Please scan a leaf."
2. Gate says another plant's leaf, or the open-set check finds the photo far from every class -> "This leaf isn't one of our supported plants (chilli, pepper, potato, rice, tomato)."
3. Disease model's confidence below the threshold -> "Not sure, please retake the photo in good light."
4. Crop model disagrees with the disease model's crop -> show the result with lower confidence.
5. Otherwise -> the disease (or healthy) and its treatment.

## Files in this folder

- `disease_training_curves.png`
- `disease_confusion_matrix.png`
- `disease_test_report.txt`
- `crop_training_curves.png`
- `crop_confusion_matrix.png`
- `crop_test_report.txt`
- `gate_training_curves.png`
- `gate_confusion_matrix.png`
- `gate_test_report.txt`
- `unsupported_leaf_openset_report.txt`
- `disease_confidence_threshold.txt`
- `disease_per_class_scores.png`
- `old_vs_new.png`

## In the app (branch model-v2, merged into main of SujayDyksrra/urban-agri-care-frontend on 14 Dec 04:22)

The backend now checks every photo before it names a disease (thresholds in `backend/models/decision.json`, all chosen on validation photos):

1. Leaf gate (threshold 0.40): "This doesn't look like a plant leaf…" / "This leaf isn't one of the plants we support…"
2. Open-set check (accept zone = 99% of each class's validation photos): "This leaf isn't one of the plants we support…"
3. Confidence below 0.40: "We're not sure about this photo. Please retake it…"

Tested through the backend's own code (`backend/tools/evaluate_model.py`, results in `evaluation_results/app_check_20261214-0402/`):

| Photos | Result |
|---|---|
| 4,551 test leaves | 94.5% answered, 98.0% of those correct; 5.5% turned away or asked to retake |
| 900 leaves of plants never trained on (grape, soybean, squash) | 82.4% turned away |
| 9,144 everyday objects (Caltech-101) | 99.5% turned away (gate test split alone: 99.7%) |
| API tests (`backend/tests`) | 6 passed |

Weakest in the app: rice (Leaf Blast 57%, Bacterial Leaf Blight 62%, Brown Spot 71%, Leaf scald 73% of test photos answered correctly). The rice v3 retrain (7,219 new rice photos) is meant to fix this.

**Live status (05:30):** the old Render service (urban-agri-care.onrender.com) belongs to another account and builds from `wawaders/urban-agri-care-backend`, so it still runs the old model. A new free service in your Render account, **https://urban-agri-care-api.onrender.com**, builds `backend/` from `SujayDyksrra/urban-agri-care-frontend` (main) and is live with the new models (`mobilenetv2-26class-v2`). Live checks: 104 test photos (4 per class), no errors (94 answered, 10 turned away); a laptop photo → "not a leaf"; grape and soybean leaves → "not one of the plants we support"; a non-image → 400. Results match the local backend exactly. The app's `EXPO_PUBLIC_API_BASE_URL` now points there (`frontend/.env.example` on main, and your local `frontend/.env`; the old one is saved as `.env.before-new-backend-20261214`).

To do: add `GROQ_API_KEY` in Render → urban-agri-care-api → Environment (until then /ask-ai answers with an error; /diagnose works). The free plan sleeps after inactivity; the first scan after a sleep can take ~50 s.

**Roll back:** set `EXPO_PUBLIC_API_BASE_URL` back to https://urban-agri-care.onrender.com (old model, still running), or `git revert 91e48a5` on main (the old model files are also kept in `~/UrbanAgriCare_local/models_backup/20261214-0402/`), or set `USE_LEAF_CHECKS=0` on Render to keep the new model but switch the checks off.

## Final model: v3 (with the extra rice photos), live since 14 Dec 09:37

**What changed:** 7,219 extra rice photos (Mendeley rice leaf dataset, CC BY 4.0; up to 1,200 per rice class) were added to a copy of the dataset (`~/UrbanAgriCare_local/Datasets_v3`). Every older photo kept its split. Look-alike copies of the same leaf (rotated, zoomed or re-lit) were grouped so each group sits in one split only. Near-copies of photos already in the dataset were left out. The disease model was retrained (278 min), and so was the leaf gate, because the old gate turned away 8% of the new rice photos.

**Decision (validation photos only, `v2_vs_v3_decision.txt`):** v3 adopted. Macro F1 0.832 → 0.980; rice 45.6% → 98.0%; every other crop went up (chilli +1.0, pepper +0.3, potato +0.3, tomato +1.0 points).

| Test photos (5,633, Datasets_v3) | Old model | v2 | v3 (final) |
|---|---:|---:|---:|
| Accuracy | — | 86.15% | **98.40%** |
| Macro F1 | — | 0.833 | **0.984** |
| Rice | — | 45.67% | **98.60%** |
| Chilli / Pepper / Potato / Tomato | — | 98.4 / 98.9 / 99.7 / 96.0% | 98.8 / 100 / 99.2 / 97.7% |
| Diseased leaves called healthy | — | — | 9 of 4,625 (0.2%) |

On the original 4,550 test photos the old model scored 48.33% and v2 96.95%. The old model is not scored on Datasets_v3.

![Rice before/after](v3_rice_before_after.png)
![Per crop](v3_per_crop.png)

Confusion matrix: `v3_disease_test_confusion_matrix.png`; training curves: `v3_disease_training_curves.png`.

**Test-photo gallery for v3:** [`gallery_v3.html`](gallery_v3.html) shows every one of the 5,633 test photos with the model's top-3 and what the app answers. Of those, 5,345 are answered correctly, 54 answered wrong, 108 'not sure', 121 'not supported' and 5 'not a leaf'. The photos are read from `~/UrbanAgriCare_local/Datasets_v3` on this Mac. Picture sheets: `gallery_v3_<crop>.png` (correct examples) and `wrong_predictions_v3_1.png`, `_2.png` (the 90 misclassified photos).

**Checks in the app for v3** (all thresholds chosen on validation photos):

- Leaf gate retrained (threshold 0.60). On its test photos it is 99.2% right. It lets through 0.26% of objects and 0.62% of other plants, and turns away 1.7% of supported leaves.
- Open-set accept zone: 99% of each class's validation photos.
- Not-sure threshold: 0.45. Answers above it are 99.0% right on validation; 2.3% of photos are asked to retake.

**Tested through the backend's own code** (`evaluation_results/app_check_20261214-0929/`):

| Photos | v2 app | v3 app (final) |
|---|---:|---:|
| Test leaves answered | 94.5% | **95.9%** |
| …of those correct | 98.0% | **99.0%** |
| Unknown plants turned away (grape, soybean, squash) | 82.4% | **87.8%** |
| Objects turned away | 99.5% | 99.4% |
| Rice classes correct (BLB / Brown Spot / Healthy / Blast / Scald / Sheath) | 57–100% | 95 / 93 / 100 / 97 / 97 / 99% |

**Weakest spot left:** rice Brown Spot vs Leaf Blast (12 validation photos). I looked at all 24 wrong rice validation photos. They are tiny early lesions that genuinely look alike, not broken or mislabelled photos, so nothing was excluded.

**Live check (09:37):** https://urban-agri-care-api.onrender.com reports `mobilenetv2-26class-v3`. A leaf of each crop (including 3 rice diseases) was named correctly, a laptop got "not a leaf", a squash leaf got "not one of the plants we support", and 104 test photos came back with no errors.

**Roll back to v2:** in Render, urban-agri-care-api → Manual Deploy → "Deploy a specific commit" → 9e397a1. Alternatively, `git revert 4bfe22c` on main and deploy.
