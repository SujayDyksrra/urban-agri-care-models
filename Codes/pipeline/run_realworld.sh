#!/bin/bash
# Real-world robustness run: prepare data, fine-tune from v3 until STOP_AT, compare old vs new.
# The current v3 model and the app's backend are only read, never changed.
# Usage: bash Codes/pipeline/run_realworld.sh [STOP_AT=HH:MM]   (resume: RESUME=<run folder> bash ...)
P=~/Desktop/Workshop-2-AI-Models
L=~/UrbanAgriCare_local
RW=$L/realworld
V3=models/runs/disease_20261214-0358
STOP_AT=${1:-19:42}
S="$P/logs/03_realworld_run1_run2/realworld_status.txt"
cd "$P" || exit 1
mkdir -p logs/01_dataset logs/02_v2_v3_training logs/03_realworld_run1_run2 logs/04_app_bundles  # logs live here (logs/README.txt)
source .venv/bin/activate
say() { echo "$(date '+%Y-%m-%d %H:%M') $*" | tee -a "$S"; }
mkdir -p "$RW"

# PlantDoc real-world photos (test only), in the background; skipped if it isn't ready in time.
(
  if [ ! -d "$RW/PlantDoc-Dataset/test" ]; then
    git clone --depth 1 https://github.com/pratikkayal/PlantDoc-Dataset.git "$RW/PlantDoc-Dataset" > "$RW/plantdoc_clone.log" 2>&1
  fi
  python -u Codes/rw_plantdoc.py --repo "$RW/PlantDoc-Dataset" --out "$RW/plantdoc" > "$RW/plantdoc_map.log" 2>&1
) &
PD=$!

if [ -z "$RESUME" ]; then
  NEG=$L/negatives/101_ObjectCategories; [ -d "$NEG" ] || NEG=$L/negatives
  say "realworld prepare: started"
  python -u Codes/rw_prepare.py --data $L/Datasets_v3 --out "$RW" --negatives "$NEG" > logs/03_realworld_run1_run2/realworld_prepare.log 2>&1 \
    || { say "realworld prepare: FAILED (logs/03_realworld_run1_run2/realworld_prepare.log); v3 untouched"; exit 1; }
  say "realworld prepare: $(grep -E '^(backgrounds|masks|phone_style)' logs/03_realworld_run1_run2/realworld_prepare.log | tr '\n' ';')"
fi

say "realworld train: started from $V3, stops by $STOP_AT (log logs/03_realworld_run1_run2/realworld_train.log)"
python -u Codes/train_realworld.py --base-run $V3 --data $L/Datasets_v3 --rw "$RW" --stop-at "$STOP_AT" \
  ${RESUME:+--resume "$RESUME"} > logs/03_realworld_run1_run2/realworld_train.log 2>&1 \
  || { say "realworld train: FAILED or stopped (logs/03_realworld_run1_run2/realworld_train.log); v3 untouched; resume with RESUME=<run folder>"; exit 1; }
NEW=$(grep -o 'DONE in .*: .*' logs/03_realworld_run1_run2/realworld_train.log | sed 's/.*: //')
say "realworld train: finished ($NEW)"

# Give PlantDoc at most 2 more minutes.
for i in $(seq 1 24); do kill -0 $PD 2>/dev/null || break; sleep 5; done
kill $PD 2>/dev/null
grep -q READY "$RW/plantdoc_map.log" 2>/dev/null && say "plantdoc: ready" || { say "plantdoc: not ready, comparing without it"; rm -rf "$RW/plantdoc"; }

say "realworld compare: started"
python -u Codes/compare_realworld.py --old $V3 --new "$NEW" --data $L/Datasets_v3 --rw "$RW" \
  --out evaluation_results/realworld > logs/03_realworld_run1_run2/realworld_compare.log 2>&1 \
  || { say "realworld compare: FAILED (logs/03_realworld_run1_run2/realworld_compare.log)"; exit 1; }
say "realworld compare: $(tail -1 logs/03_realworld_run1_run2/realworld_compare.log) $(grep LEAF_CROP logs/03_realworld_run1_run2/realworld_compare.log) (evaluation_results/realworld/report.txt)"
say "REALWORLD DONE"
