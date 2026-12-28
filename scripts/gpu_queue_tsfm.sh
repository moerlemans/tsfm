#!/usr/bin/env bash
# Big-TSFM benchmark runs on the GPU (run before our own training).
# Uses the ~/.venvs/tsfm-<model>-gpu envs (CUDA torch). Runners resume per station and skip finished
# stations, so CPU results already on disk are kept. Only start once the GPU is free and the
# CPU covariate queue is stopped (pkill -f cpu_queue_covars.sh; pkill -f tsfm_runners).
#   nohup bash scripts/gpu_queue_tsfm.sh >> ~/data/tsfm/gpu_queue_tsfm.log 2>&1 &
# Origins thinned (T2/T3 every 4th day, T4 every 8th; subsets of the full CPU origin set) after measuring GPU speed.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export TSFM_DEVICE=cuda PYTHONPATH=. OMP_NUM_THREADS=4
stride() { case $1 in T4) echo 8;; *) echo 4;; esac; }  # origin thinning (GPU time)
# Timestral-209M on T4 (0.17 fc/s) was first run with --stride-days 16, then completed to the every-8th-day grid.
run() {  # task model-env module-args...
  local task=$1 env=$2; shift 2
  $HOME/.venvs/tsfm-$env-gpu/bin/python -m baselines.tsfm_runners.$env.run "$@" --task $task --years 2024 2025 --stride-days $(stride $task)
}
# T2 leftovers first (TimesFM-3 resumes where the CPU run stopped), then T3, T4; lightest model first.
run T2 timesfm3
run T2 t0
run T2 timestral --size 209M
for task in T3 T4; do
  run $task timestral --size 5M
  run $task chronos2
  run $task timesfm3
  run $task t0
  run $task timestral --size 209M
done
echo "gpu tsfm queue done"
