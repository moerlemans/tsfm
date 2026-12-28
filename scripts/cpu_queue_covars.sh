#!/usr/bin/env bash
# Big-TSFM runs with covariates (T2 by default) on CPU while the GPU is busy, lightest model first.
# Runners resume per station, so it is safe to pause and restart:
#   pkill -f cpu_queue_covars.sh; pkill -f tsfm_runners
#   TASKS="T2" THREADS=8 nohup nice -n 19 bash scripts/cpu_queue_covars.sh >> ~/data/tsfm/cpu_queue_covars.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
T=${THREADS:-8}
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T PYTHONPATH=.
run() {  # task model-env module-args...
  local task=$1 env=$2; shift 2
  $HOME/.venvs/tsfm-$env/bin/python -m baselines.tsfm_runners.$env.run "$@" --task $task --years 2024 2025
}
for task in ${TASKS:-T2}; do   # order = CPU smoke-test speed on T2 (s/forecast: chronos 1.1, timesfm 2.6, t0 3.3, timestral-209M 4.5)
  run $task timestral --size 5M
  run $task chronos2
  run $task timesfm3
  run $task t0
  run $task timestral --size 209M
done
echo "covars queue done"
