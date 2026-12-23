#!/bin/bash
# After rw3_blend.py: two-output tflite + open-set file, backend bundle, then score run 3 everywhere v4 was scored.
#   bash Codes/run3_finish.sh <model dir> <bundle out dir> <tag>   (tag names features/<tag>/, *_<tag>_eval.json, <tag>_field_views.npz)
set -u
cd ~/Desktop/Workshop-2-AI-Models || exit 1
R=$1
B=$2
TAG=$3
PY=.venv/bin/python
BPY=~/Desktop/urban-agri-care-frontend/backend/.venv/bin/python   # run only; the backend copy below is read-only
BACK=/private/tmp/claude-501/s/486255897823/scratchpad/backend_copy2
O=evaluation_results/v4_accuracy_check/features
L=logs/run3
DATA=~/UrbanAgriCare_local/Datasets_v3
RW=~/UrbanAgriCare_local/realworld

nice -n 5 $PY -u Codes/confidence_threshold.py "$R/disease_classifier.tflite" --data $DATA > $L/threshold_$TAG.log 2>&1 || echo "threshold failed"
nice -n 5 $PY -u Codes/openset.py "$R" --data $DATA --unseen ~/UrbanAgriCare_local/other_leaves_heldout --unseen ~/UrbanAgriCare_local/negatives > $L/openset_$TAG.log 2>&1 || { echo "openset failed"; exit 1; }
nice -n 5 $PY -u Codes/build_decision.py --disease-run "$R" --crop-run models/runs/crop_20261214-0124 --gate-run models/runs/gate_20261214-0855 --out $B > $L/build_decision_$TAG.log 2>&1 || echo "build_decision failed"
T=$B/disease_classifier.tflite
[ -f $T ] || { echo "no bundle tflite"; exit 1; }
mkdir -p $O/$TAG
nice -n 5 $BPY Codes/field_score.py --backend $BACK --name field_test --manifest $RW/field_test/manifest.csv --out $O/$TAG --tflite $T > $L/score_field_$TAG.log 2>&1
nice -n 5 $BPY Codes/field_score.py --backend $BACK --name clean_test --root "$DATA/*/test" --out $O/$TAG --tflite $T > $L/score_clean_$TAG.log 2>&1
nice -n 5 $BPY Codes/field_score.py --backend $BACK --name phone_style_test --root "$RW/phone_style/test" --out $O/$TAG --tflite $T > $L/score_phone_$TAG.log 2>&1
nice -n 5 $BPY Codes/field_score.py --backend $BACK --name plantdoc_all --root "$RW/field_sources/plantdoc_*" --out $O/$TAG --tflite $T > $L/score_plantdoc_$TAG.log 2>&1
for s in field_test clean_test phone_style_test plantdoc_all; do
  $PY Codes/field_eval.py --npz $O/$TAG/$s.npz --out $O/${s}_${TAG}_eval.json > /dev/null
done
$PY Codes/field_eval.py --npz $O/$TAG/field_test.npz --subset evaluation_results/v4_accuracy_check/balanced_50_v2.csv --out $O/balanced50v2_${TAG}_eval.json
$PY Codes/healthy_eval.py --npz $O/$TAG/field_test.npz --out $O/healthy_field_test_$TAG.json
~/UrbanAgriCare_local/collect-venv/bin/python Codes/make_views_npz.py --scores $O/$TAG/field_test.npz --tflite $T --out $O/${TAG}_field_views.npz
echo RUN3_FINISH DONE $TAG
