#!/bin/bash
# Scores all five model versions on the normal test set, phone-style test set and PlantDoc (for FINAL_REPORTS).
cd ~/Desktop/Workshop-2-AI-Models || exit 1
source .venv/bin/activate
F=evaluation_results/FINAL_REPORTS
D=~/UrbanAgriCare_local/Datasets_v3
RW=~/UrbanAgriCare_local/realworld
declare -a V=(
  "v1|models/urban_agri_care_finetuned.keras"
  "v2|models/runs/disease_20261213-2155/disease_classifier.tflite"
  "v3|models/runs/disease_20261214-0358/disease_classifier.tflite"
  "run1|models/runs/disease_rw_20261221-1910/disease_classifier.tflite"
  "run2|models/runs/disease_rw2/disease_classifier.tflite"
)
for e in "${V[@]}"; do
  ver=${e%%|*}; m=${e#*|}
  nice -n 10 python -u Codes/evaluate.py --task disease --model "$m" --data $D --out $F/$ver/normal_test > $F/$ver.normal_test.log 2>&1 || echo "$ver normal_test FAILED"
  nice -n 10 python -u Codes/evaluate.py --task disease --model "$m" --data $D --folder $RW/phone_style/test --out $F/$ver/phone_style > $F/$ver.phone_style.log 2>&1 || echo "$ver phone_style FAILED"
  nice -n 10 python -u Codes/evaluate.py --task disease --model "$m" --data $D --folder $RW/plantdoc/test --out $F/$ver/plantdoc > $F/$ver.plantdoc.log 2>&1 || echo "$ver plantdoc FAILED"
  echo "$ver done"
done
nice -n 10 python -u Codes/test_gallery.py models/runs/disease_rw2 --data $D --out $F/run2/gallery --suffix _run2 > $F/run2.gallery.log 2>&1 || echo "gallery FAILED"
echo EVAL ALL DONE
