# Urban Agri-Care leaf disease models

## Where everything is (Dec 2026)

| What | Where |
|---|---|
| **All results on one page** (current app first, then history: v1, v2, v3, run 1, run 2, run 3; accuracy, F1, confusion matrices, training curves, galleries, leaf gate, logs) | `evaluation_results/FINAL_REPORTS/index.html` (file list in its `README.txt`) |
| Model in the app (v4 = run 2, 26 classes), since 22 Dec | `models/runs/disease_rw2`, app bundle `models/backend_bundle_rw2` |
| App's field add-on (plant known: disease layers for tomato, potato, pepper; healthy layer; field-photo layer) | in the app repo: `backend/field_head.py`, `backend/models/field_head.npz`; recomputed results: `Codes/app_now_eval.py` |
| Final accuracy check (current app, v4 vs run 3, 4,364 real field photos) | `evaluation_results/v4_accuracy_check/test_data.html` and `real_world.html` |
| Run 3 (23 Dec): **not used, not cleared** (half its field training photos are PlantWild, CC BY-NC-ND) | `models/runs/disease_rw3_20261223-1749` (see `LICENCE_WARNING.txt`), bundles `models/backend_bundle_rw3`, `_rw3_strict` |
| Earlier models (history, not used) | v1 `models/urban_agri_care_finetuned.keras`, v2 `models/runs/disease_20261213-2155`, v3 `models/runs/disease_20261214-0358`, run 1 `models/runs/disease_rw_20261221-1910` |
| Leaf gate in the app | `models/runs/gate_20261214-0855` (fine-tune attempts not installed: `models/runs/gate_rw_attempt*`) |
| Logs, by stage | `logs/` (see `logs/README.txt`) |
| Dataset sources and download links | `raw_data/DATASET_SOURCES.md` |
| Pipeline scripts | `Codes/pipeline/` (real-world fine-tune: `run_realworld.sh`; report page: `python Codes/build_final_report.py`) |

The sections below describe the original 29-class setup; the app now uses the 26-class models above.

Code to train, test and export the two leaf models used by the Urban Agri-Care app:

| Model | Classes | What it answers | File the backend loads |
|---|---|---|---|
| Disease | 29 (5 crops, each with a "healthy" class) | healthy, or which disease | `disease_classifier.tflite` + `disease_class_names.json` |
| Crop | 5 (Chilli, Pepper, Potato, Rice, Tomato) | which crop (a cross-check) | `crop_classifier.tflite` + `crop_names.json` |

Both are MobileNetV2 networks pretrained on ImageNet and fine-tuned on leaf photos. The input is a 224x224 RGB photo scaled to -1..1, exactly as `backend/classifier.py` prepares it.

**The only missing piece is the `Datasets/` folder.** The leaf photos are too big for GitHub, so they are not in the repo. Everything else is ready and tested.

## Why the old models were stuck at 53-58%

`train_model.py`, `fine_tune_model.py` and `train_crop_model.py` read the photos class by class and shuffled only inside a 512-photo window. Each epoch therefore showed the model one class after another, and it ended up favouring the classes it saw last: the old report shows `Tomato_healthy` predicted for almost everything (recall 99%, precision 20%). Training accuracy reached 89% while validation stayed at 56%.

`Codes/train.py` fixes that and adds the other things a good model needs:

1. **Proper shuffling**: the whole training set is shuffled every epoch.
2. **Preprocessing that matches the app**: same resize filter (antialiased bilinear, like PIL in the backend), same -1..1 scaling, same class order.
3. **Augmentation**: random flips, rotations, zoom, shifts, brightness and contrast, so the model copes with real phone photos.
4. **Two-stage training**: first the new top layer on a frozen MobileNetV2, then fine-tuning of its last 60 layers with a small learning rate.
5. **Class balance**: rare classes (e.g. `Chilli__Damping_Off`, `Potato___healthy`) get more weight.
6. **Label smoothing, best-epoch checkpoints, early stopping and learning-rate drops**, so the number of epochs needn't be guessed.
7. **Export and checks**: writes the `.tflite` file, checks it gives the same answers as the Keras model using the backend's own runtime, then scores it on the test photos with the backend's own image code.

The old scripts are kept, with their shuffling bug fixed, but use `train.py`.

## 1. Build the Datasets folder (once)

**From the raw downloads (recommended).** If you have the datasets as downloaded (a folder containing `Chilli Plant Diseases Dataset/`, `Rice_Leaf_AUG/` and `archive/PlantVillage/`), let the script build clean splits. Do step 2 first, then:

```bash
python Codes/prepare_datasets.py --raw "raw_data/DATASET" --dry-run   # look first
python Codes/prepare_datasets.py --raw "raw_data/DATASET"
```

Why this matters: in the raw chilli dataset almost every valid/test photo is also in train as a rotated or flipped copy (`ROTATE90-...`, `FLIPV-...`), and most rice photos are `aug_*` copies. A model can then score high on test just by remembering photos. The script removes duplicates, keeps each photo and its rotated/flipped copies in one split, keeps only originals in valid/test, leaves out the untraceable rice `aug_*` copies (`--rice-aug train` keeps them, in train only), and splits every class 70/15/15. It only copies; the raw folder is only read. If the photos are in iCloud, first right-click the folder in Finder and choose **Download Now**.

Options:

- `--drop "Chilli__Damping_Off"` (repeat for several) leaves a class out. It is listed in `Datasets/dropped_classes.txt`, so training, checking and evaluation use only the remaining classes, and the model outputs only those. The backend accepts any subset of the 29 names.
- Extra real photos go in `<raw>/extra/<class name>/`, using the 29 class names. They're added to the matching dataset, checked by content against every other photo, and split 70/15/15.
- `--max-side 384` is the default. Each photo is saved as a quality-95 JPEG no bigger than 384 px, which uses about a tenth of the disk space. The model looks at 224x224 anyway. `--max-side 0` copies the photos unchanged.

**Or from K-Hai's prepared folders.** Unzip them here so you have `Datasets/Chilli_Cleaned`, `Datasets/Rice_Cleaned_Complete` and `Datasets/PlantVillage_Cleaned`, each with `train/ valid/ test/`. Note their chilli splits have the leak described above, so their test scores are too optimistic.

Either way the result looks like this, with the 29 class names from `models/class_names.json`:

```
Workshop-2-AI-Models/
  Datasets/
    Chilli_Cleaned/         train/  valid/  test/   (one folder per class inside each)
    Rice_Cleaned_Complete/  train/  valid/  test/
    PlantVillage_Cleaned/   train/  valid/  test/
```

## 2. Set up Python (once)

In VS Code, open this folder, then **Terminal > New Terminal**:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

You'll see `(.venv)` at the start of the line. Run `source .venv/bin/activate` again in every new terminal. If `pip install tensorflow` fails, your Python is too new or too old: install Python 3.12 from python.org and use `python3.12 -m venv .venv`.

Optional: check the whole pipeline works before you have the photos (about 3 minutes; it uses fake images in a temporary folder and touches nothing here):

```bash
python Codes/smoke_test.py
```

It should end with `All steps passed`.

## 3. Check the dataset

```bash
python Codes/check_dataset.py --full
```

This checks the folder layout and class names, counts photos per class and split, opens every photo, and finds photos that appear in both train and test (which makes test scores look better than they are). Broken photos and test/valid copies of training photos are written to `Datasets/bad_images.txt`, which training and evaluation skip. Nothing is deleted. It must end with `READY to train`.

## 4. Train

```bash
python Codes/train.py --task disease
python Codes/train.py --task crop
```

Each run prints Stage 1 and Stage 2 with `val_accuracy` per epoch and stops by itself when it stops improving. Without a graphics card, expect roughly 1 to 3 hours per model on a laptop, so keep it plugged in and awake. Google Colab with a free T4 GPU takes about 15 to 30 minutes (see "Train on Google Colab" below).

Each run writes a new folder, e.g. `models/runs/disease_20261214-0930/`, and never overwrites older models:

| File | What it is |
|---|---|
| `disease_classifier.tflite`, `disease_class_names.json` | The two files the backend needs |
| `disease_classifier.keras` | The full Keras model, to retrain or re-export later |
| `test_report.txt` | Test accuracy, top-3, per-dataset and per-class scores, healthy-vs-diseased accuracy, common mix-ups |
| `test_confusion_matrix.png` / `.csv` | Which classes get confused |
| `history.png`, `history.json`, `training_log.csv` | Accuracy and loss per epoch |
| `metadata.json` | Settings, photo counts, class weights, versions and results |

Handy options (`python Codes/train.py --help` lists all):

| Option | When to use it |
|---|---|
| `--batch 16` | You run out of memory |
| `--limit-per-class 100` | A quick trial run on a subset |
| `--fine-epochs 40 --patience 8` | You have time and want the last bit of accuracy |
| `--unfreeze 100` | Fine-tune more of MobileNetV2 (helps with lots of photos) |

The commands in the earlier guide (`python Codes/train_fixed.py --task disease`) still work and run `train.py`.

## 5. Compare with the old model

```bash
python Codes/evaluate.py --task disease \
  --model models/urban_agri_care_finetuned.keras \
  --model models/runs/disease_<date-time>/disease_classifier.tflite
python Codes/evaluate.py --task crop \
  --model models/crop_classifier.keras \
  --model models/runs/crop_<date-time>/crop_classifier.tflite
```

It scores every model on the same test photos, the same way the app does, and ends with a side-by-side table. Reports land in `evaluation_results/`. Your own phone photos are the most honest test. Put them in `my_photos/<class name>/` (class names from `models/class_names.json`, any subset) and add `--folder my_photos` to the command above. Or try single photos:

```bash
python Codes/predict.py path/to/leaf.jpg
```

## 6. Put the new models into the app

Only when the new model scores higher:

```bash
python Codes/copy_to_backend.py models/runs/disease_<date-time>
python Codes/copy_to_backend.py models/runs/crop_<date-time>
```

It copies the two files into `~/Desktop/urban-agri-care-frontend/backend/models/` (add `--backend <path>` if your backend is elsewhere) after backing up the current ones to `backend/models_backup/<date-time>/`. Then, in the app repo:

1. Change `MODEL_VERSION` in `backend/classifier.py` to `"mobilenetv2-finetuned-29class-v2"`.
2. Try it locally: `uvicorn main:app --reload`, open http://127.0.0.1:8000/docs and send a leaf photo to the diagnose endpoint.
3. Commit the two `.tflite` files and `classifier.py` (not `models_backup/`) and push. Render redeploys by itself. Memory use doesn't change: the new models have the same size and design (about 9 MB each).

## Train on Google Colab (faster, free GPU)

1. Zip this whole folder, including `Datasets/`, as `Workshop-2-AI-Models.zip` and upload it to Google Drive (My Drive).
2. Open `Colab_Training.ipynb` in Colab (File > Upload notebook), choose **Runtime > Change runtime type > T4 GPU**, and run the cells top to bottom.
3. The last cell saves `models_runs.zip` to your Drive. Unzip it into `models/runs/` here and continue from step 5.

## Files

| File | Purpose |
|---|---|
| `Codes/train.py` | Train a model (recommended) |
| `Codes/prepare_datasets.py` | Build leak-free train/valid/test splits from the raw downloads |
| `Codes/check_dataset.py` | Check the dataset before training |
| `Codes/evaluate.py` | Score and compare models like the backend does |
| `Codes/predict.py` | Classify single photos |
| `Codes/export_tflite.py` | Convert any `.keras` model to `.tflite` |
| `Codes/copy_to_backend.py` | Install a trained model in the app's backend, with a backup |
| `Codes/smoke_test.py` | Test the whole pipeline on fake images |
| `Codes/agri_common.py`, `Codes/model_io.py` | Shared code: class list, preprocessing, model building, export |
| `Codes/train_fixed.py` | Same as `train.py` (kept for the earlier guide) |
| `Codes/train_model.py`, `fine_tune_model.py`, `train_crop_model.py` | K-Hai's original scripts, shuffling fixed, kept for reference |
| other `Codes/*.py` | K-Hai's dataset preparation and audit scripts |

## If something goes wrong

| Problem | Fix |
|---|---|
| `No Datasets folder` or `missing folder ...` | Unzip so the paths match step 1, or pass `--data <folder>` |
| `Class folders don't match the 29 classes` | Rename the listed folders to the names in `models/class_names.json` |
| Out of memory / laptop freezes | `--batch 16` (or 8) |
| Training is very slow | Use Colab (above). On an Apple Silicon Mac, `pip install tensorflow-metal` can use the GPU |
| A class still scores low | Add more, varied photos of it to its `train/` folder and retrain |
| Great test score but the app gets real photos wrong | The test photos look like the training photos. Put 20-30 of your own phone photos per class in `my_photos/<class name>/` and run `python Codes/evaluate.py --model <model> --folder my_photos` |
| The backend says `No treatments.json label` or `output size does not match` | The `.tflite` and names file came from different runs; copy both from the same run with `copy_to_backend.py` |
