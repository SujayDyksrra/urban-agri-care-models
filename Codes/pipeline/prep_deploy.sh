#!/bin/bash
# Put the new models into the app worktree (model-v2) and test them through the backend's own code.
# Usage: prep_deploy.sh <disease run> <crop run> <gate run or ""> [<data dir>]
set -e
P=~/Desktop/Workshop-2-AI-Models
L=~/UrbanAgriCare_local
B=$L/app-model-v2/backend
D=$1; C=$2; G=$3; DATA=${4:-$L/Datasets}
TS=$(date +%Y%m%d-%H%M)
OUT=$P/evaluation_results/app_check_$TS
mkdir -p "$OUT"
cd "$P"
.venv/bin/python Codes/build_decision.py --disease-run "$D" --crop-run "$C" ${G:+--gate-run "$G"} \
  --out "$P/models/backend_bundle_$TS" | tee "$OUT/decision_notes.txt"
mkdir -p "$L/models_backup/$TS"
cp -p "$B"/models/* "$L/models_backup/$TS/"
cp -p "$P/models/backend_bundle_$TS"/{disease_classifier.tflite,disease_class_names.json,crop_classifier.tflite,crop_names.json,decision.json} "$B/models/"
for f in gate_classifier.tflite gate_names.json; do
  [ -f "$P/models/backend_bundle_$TS/$f" ] && cp -p "$P/models/backend_bundle_$TS/$f" "$B/models/"
done
cd "$B"
PY=$L/backend-venv/bin/python
$PY tools/evaluate_model.py "$DATA"/*/test \
  --reject $L/other_leaves_heldout --reject $L/negatives/101_ObjectCategories --limit 0 > "$OUT/backend_test.txt" 2>&1
TEST_LEAF_DIR="$DATA/PlantVillage_Cleaned/test" $PY -m pytest tests -q > "$OUT/pytest.txt" 2>&1
echo "backup of the old models: ~/UrbanAgriCare_local/models_backup/$TS" >> "$OUT/decision_notes.txt"
echo "OK $OUT"
