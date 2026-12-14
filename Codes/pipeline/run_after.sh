#!/bin/bash
# After the overnight run: confidence threshold, gate, open-set check, morning report,
# then (if validation accuracy < 95%) one improvement run of the disease model.
P=~/Desktop/Workshop-2-AI-Models
L=~/UrbanAgriCare_local
DATA=$L/Datasets
S="$P/overnight_status.txt"
cd "$P" || exit 1
source .venv/bin/activate
say() { echo "$(date '+%Y-%m-%d %H:%M') $*" >> "$S"; }
until grep -qE "ALL DONE|STOPPED" "$S"; do sleep 60; done
grep -q "ALL DONE" "$S" || exit 1
D=$(ls -td models/runs/disease_2* | grep -v quick | head -1)
C=$(ls -td models/runs/crop_2* | grep -v quick | head -1)

say "threshold: started"
python -u Codes/confidence_threshold.py "$D/disease_classifier.tflite" --data "$DATA" > threshold.log 2>&1 \
  && say "threshold: finished" || say "threshold: failed (threshold.log)"

say "gate: started (log train_gate.log)"
python -u Codes/train_gate.py --data "$DATA" --negatives $L/negatives --other-leaves $L/other_leaves > train_gate.log 2>&1 \
  || { say "gate: failed, retrying with --batch 16"; python -u Codes/train_gate.py --data "$DATA" --negatives $L/negatives \
       --other-leaves $L/other_leaves --batch 16 > train_gate_retry.log 2>&1; } \
  && say "gate: finished" || say "gate: failed (train_gate*.log)"
G=$(ls -td models/runs/gate_2* 2>/dev/null | head -1)

say "openset: started"
python -u Codes/openset.py "$D" --data "$DATA" --unseen $L/other_leaves_heldout --unseen $L/negatives > openset.log 2>&1 \
  && say "openset: finished" || say "openset: failed (openset.log)"

python -u Codes/morning_report.py --disease-run "$D" --crop-run "$C" ${G:+--gate-run "$G"} > morning_report.log 2>&1 \
  && say "REPORT READY: evaluation_results/morning_report/summary.md" || say "report: failed (morning_report.log)"

VAL=$(python -c "import json;print(json.load(open('$D/metadata.json'))['best_val_accuracy'])")
if python -c "import sys;sys.exit(0 if $VAL < 0.95 else 1)"; then
  say "improvement run: started (disease val acc $VAL < 0.95; --fine-epochs 40 --patience 8 --unfreeze 100; log train_disease_improve.log)"
  python -u Codes/train.py --task disease --data "$DATA" --fine-epochs 40 --patience 8 --unfreeze 100 > train_disease_improve.log 2>&1 \
    && say "improvement run: finished" || say "improvement run: failed (train_disease_improve.log)"
else
  say "improvement run: not needed (disease val acc $VAL)"
fi
say "AFTER-RUN DONE"
