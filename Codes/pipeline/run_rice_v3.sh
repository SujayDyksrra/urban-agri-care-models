#!/bin/bash
# Rice v3: waits for the gate training, then builds Datasets_v3
# (v2 + new rice photos, old splits unchanged), retrains the disease model on it and compares.
P=~/Desktop/Workshop-2-AI-Models
L=~/UrbanAgriCare_local
RAW="$HOME/Desktop/SEM 3/WORKSHOP/DATASET"
S="$P/logs/02_v2_v3_training/overnight_status.txt"
cd "$P" || exit 1
mkdir -p logs/01_dataset logs/02_v2_v3_training logs/03_realworld_run1_run2 logs/04_app_bundles  # logs live here (logs/README.txt)
source .venv/bin/activate
say() { echo "$(date '+%Y-%m-%d %H:%M') $*" >> "$S"; }

# The rice photos are in DATASET/extra/<rice class>/ (see DATASET/extra/STATUS.txt).
# Start as soon as the gate model is trained (only one training at a time); the lighter
# open-set check, report and app tests run alongside.
until grep -qE "gate: (finished|failed)" "$S"; do sleep 30; done
while pgrep -f train_gate.py >/dev/null; do sleep 30; done

ONLY=(); for c in "Bacterial Leaf Blight" "Brown Spot" "Healthy Rice Leaf" "Leaf Blast" "Leaf scald" "Sheath Blight"; do ONLY+=(--only "$c"); done
say "v3 dataset: building (log logs/01_dataset/build_v3.log)"
python -u Codes/add_extra_photos.py --base $L/Datasets --out $L/Datasets_v3 --extra "$RAW/extra" "${ONLY[@]}" \
  --max-per-class 1200 > logs/01_dataset/build_v3.log 2>&1 || { say "v3 dataset: failed (logs/01_dataset/build_v3.log)"; exit 1; }
python -u Codes/check_dataset.py --data $L/Datasets_v3 --full > logs/01_dataset/check_dataset_v3.log 2>&1
grep -q "READY" logs/01_dataset/check_dataset_v3.log || { say "v3 dataset: check failed (logs/01_dataset/check_dataset_v3.log)"; exit 1; }
say "v3 dataset: built and checked, READY"

say "v3 train disease: started (log logs/02_v2_v3_training/train_disease_v3.log)"
python -u Codes/train.py --task disease --data $L/Datasets_v3 > logs/02_v2_v3_training/train_disease_v3.log 2>&1 \
  || { say "v3 train: failed, retrying with --batch 16"; python -u Codes/train.py --task disease --data $L/Datasets_v3 --batch 16 > logs/02_v2_v3_training/train_disease_v3_retry.log 2>&1; } \
  || { say "v3 train disease: failed (logs/02_v2_v3_training/train_disease_v3*.log); keeping v2"; exit 1; }
V3=$(ls -td models/runs/disease_2* | grep -v quick | head -1)
say "v3 train disease: finished ($V3)"

V2=models/runs/disease_20261213-2155
python -u Codes/compare_v3.py --old $V2/disease_classifier.tflite --new $V3/disease_classifier.tflite \
  --data $L/Datasets_v3 --out evaluation_results/v2_vs_v3 > logs/02_v2_v3_training/compare_v3.log 2>&1 || { say "v3 compare: failed (logs/02_v2_v3_training/compare_v3.log); keeping v2"; exit 1; }
if [ "$(tail -1 logs/02_v2_v3_training/compare_v3.log)" = "ADOPT" ]; then
  python -u Codes/confidence_threshold.py "$V3/disease_classifier.tflite" --data $L/Datasets_v3 > logs/02_v2_v3_training/threshold_v3.log 2>&1
  python -u Codes/openset.py "$V3" --data $L/Datasets_v3 --unseen $L/other_leaves_heldout --unseen $L/negatives > logs/02_v2_v3_training/openset_v3.log 2>&1
  say "v3 ADOPT: better on validation (see evaluation_results/v2_vs_v3/decision.txt); threshold + open-set redone; goes live after 11:00"
else
  say "v3 KEEP v2: v3 not better on validation (see evaluation_results/v2_vs_v3/decision.txt)"
fi
say "RICE V3 DONE"
