#!/bin/bash
# After the morning report: picture gallery of the best disease model's test answers.
P=~/Desktop/Workshop-2-AI-Models; S="$P/logs/02_v2_v3_training/overnight_status.txt"
cd "$P" || exit 1; source .venv/bin/activate
mkdir -p logs/01_dataset logs/02_v2_v3_training logs/03_realworld_run1_run2 logs/04_app_bundles  # logs live here (logs/README.txt)
say() { echo "$(date '+%Y-%m-%d %H:%M') $*" >> "$S"; }
until grep -qE "REPORT READY|report: failed|STOPPED" "$S"; do sleep 60; done
D=$(ls -td models/runs/disease_2* | grep -v quick | head -1)
say "gallery: started ($D)"
python -u Codes/test_gallery.py "$D" --data ~/UrbanAgriCare_local/Datasets > logs/02_v2_v3_training/gallery.log 2>&1 \
  && say "gallery: finished (evaluation_results/morning_report/gallery.html)" || say "gallery: failed (logs/02_v2_v3_training/gallery.log)"
