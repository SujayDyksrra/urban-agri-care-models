#!/bin/bash
# Overnight run: dataset build -> check -> train disease -> train crop -> compare with old models.
# Status lines go to ~/Desktop/Workshop-2-AI-Models/overnight_status.txt; each step has its own log there.
P=~/Desktop/Workshop-2-AI-Models
DATA=~/UrbanAgriCare_local/Datasets
RAW="$HOME/Desktop/SEM 3/WORKSHOP/DATASET"
S="$P/overnight_status.txt"
cd "$P" || exit 1
source .venv/bin/activate
say() { echo "$(date '+%Y-%m-%d %H:%M') $*" >> "$S"; }
fail() { say "FAILED: $*"; say "STOPPED"; exit 1; }

say "overnight run started (pid $$)"
# 1. Dataset build (a build already running is waited for; otherwise one is started)
if [ ! -f "$DATA/split_manifest.csv" ]; then
  if pgrep -f "prepare_datasets.py" >/dev/null; then
    say "build: waiting for the running dataset build (fetching photos from iCloud)"
    while pgrep -f "prepare_datasets.py" >/dev/null; do sleep 30; done
  else
    say "build: started"
    python -u Codes/prepare_datasets.py --raw "$RAW" --out "$DATA" --drop "Chilli__Damping_Off" \
      --drop "Chilli __Whitefly" --drop "Chilli __Yellowish" > prepare.log 2>&1
  fi
  grep -q "^Copied" prepare.log && [ -f "$DATA/split_manifest.csv" ] || fail "build (see prepare.log)"
fi
say "build: finished ($(grep '^Copied' prepare.log | cut -c1-60))"

# 2. Check
say "check_dataset: started"
python -u Codes/check_dataset.py --data "$DATA" --full > check_dataset.log 2>&1
grep -q "READY" check_dataset.log || fail "check_dataset (see check_dataset.log)"
say "check_dataset: finished, READY"

# 3-4. Training, retried once with --batch 16
train() {
  local task=$1
  say "train $task: started (log train_$task.log)"
  if python -u Codes/train.py --task "$task" --data "$DATA" > "train_$task.log" 2>&1; then
    say "train $task: finished"; return 0; fi
  say "train $task: failed, retrying with --batch 16 (log train_${task}_retry.log)"
  if python -u Codes/train.py --task "$task" --data "$DATA" --batch 16 > "train_${task}_retry.log" 2>&1; then
    say "train $task: finished (retry)"; return 0; fi
  return 1
}
train disease || fail "train disease"
train crop || fail "train crop"

# 5. Compare old and new models on the same test photos
NEW_D=$(ls -td models/runs/disease_2* | grep -v quick | head -1)
NEW_C=$(ls -td models/runs/crop_2* | grep -v quick | head -1)
say "evaluate: started ($NEW_D, $NEW_C)"
python -u Codes/evaluate.py --task disease --data "$DATA" --model models/urban_agri_care_finetuned.keras \
  --model "$NEW_D/disease_classifier.tflite" > evaluate_disease.log 2>&1 || say "evaluate disease: failed (see evaluate_disease.log)"
python -u Codes/evaluate.py --task crop --data "$DATA" --model models/crop_classifier.keras \
  --model "$NEW_C/crop_classifier.tflite" > evaluate_crop.log 2>&1 || say "evaluate crop: failed (see evaluate_crop.log)"
say "evaluate: finished (evaluation_results/)"
say "ALL DONE"
