#!/usr/bin/env bash
# CPU-only work queue while the GPU is busy: KNMI clean -> reference baselines -> big-TSFM T1 runs.
# Every step resumes (download per file, runners per station), so it is safe to kill and restart:
#   pkill -f cpu_queue.sh; pkill -f tsfm_runners       # pause (e.g. before training needs the CPU)
#   nohup nice -n 19 bash scripts/cpu_queue.sh > ~/data/tsfm/cpu_queue.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=.
PY=$UV_PROJECT_ENVIRONMENT/bin/python

while pgrep -a -x python3\?.* 2>/dev/null | grep -q "data_knmi.download"; do sleep 60; done  # match python processes only
[ -d "$TSFM_DATA/knmi/clean" ] && [ "$(ls $TSFM_DATA/knmi/clean | wc -l)" -gt 0 ] || $PY -m data_knmi.clean

for years in "2022 2023" "2024 2025"; do
  f="$TSFM_RUNS/forecasts/references__T1__${years// /-}.parquet"
  [ -f "$f" ] || $PY -m eval.run_knmi --task T1 --years $years --out "$f" --models persistence seasonal_naive climatology
done

run() {  # model-env module-args...
  local env=$1; shift
  $HOME/.venvs/tsfm-$env/bin/python -m baselines.tsfm_runners.$env.run "$@" --task T1 --years 2024 2025
}
run timestral --size 5M
run chronos2
run timestral --size 209M
run t0
run timesfm3
echo "queue done"
