#!/usr/bin/env bash
# Runs after scripts/cpu_queue.sh: LightGBM baseline for T1-T4 (CPU only, skips tasks already done).
#   nohup nice -n 19 bash scripts/cpu_queue_lgbm.sh > ~/data/tsfm/cpu_queue_lgbm.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export CUDA_VISIBLE_DEVICES=
while pgrep -f "bash scripts/cpu_queue.sh" > /dev/null; do sleep 120; done
for task in T1 T2 T3 T4; do
  [ -f "$TSFM_RUNS/forecasts/lightgbm__${task}.json" ] && continue
  $UV_PROJECT_ENVIRONMENT/bin/python -m baselines.lgbm --task $task --threads ${LGBM_THREADS:-4}
done
echo "lgbm queue done"
