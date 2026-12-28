#!/usr/bin/env bash
# Pilot runs back to back on the GPU, each followed by an eval on the KNMI validation years (2022-23).
#   nohup bash scripts/pilot_queue.sh >> ~/runs/tsfm/logs/pilot_queue.log 2>&1 &
# 8000 steps x 16k tokens = 131M tokens, ~66 min at the measured 33k tok/s (fp32, train/bench.py).
# prior.length up to 2048 so that the validation evals (context 1024 + 48) are within the training lengths.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH=.
PY=$HOME/.venvs/tsfm/bin/python
LOGS=$TSFM_RUNS/logs
VAL=$TSFM_RUNS/forecasts/val
mkdir -p "$LOGS" "$VAL"
COMMON="train.steps=8000 prior.length=[256,2048]"

pilot() {  # name, overrides...
  local name=$1; shift
  echo "== $(date +%H:%M) train $name"
  $PY -m train.loop configs/pilot.yaml name=$name $COMMON "$@" > "$LOGS/$name.log" 2>&1
}
evaluate() {  # name, task, stride
  echo "== $(date +%H:%M) eval $1 $2"
  $PY -m eval.run_knmi --task $2 --stride-days $3 --device cuda --models ours:$TSFM_RUNS/$1/last.pt \
    --out "$VAL/$1__$2.parquet" >> "$LOGS/$1.eval.log" 2>&1
}

pilot pilot1 prior.phase=1
evaluate pilot1 T1 4
pilot pilot1_noweather prior.phase=1 prior.p_weather=0
evaluate pilot1_noweather T1 4
pilot pilot2 prior.phase=2
for t in T1 T2 T3; do evaluate pilot2 $t 4; done
pilot pilot3 prior.phase=3 "prior.n_variates=[1,32]" prior.p_univariate=0.25 prior.p_weather=0.3
for t in T1 T2 T3; do evaluate pilot3 $t 4; done
evaluate pilot3 T4 8
echo "== $(date +%H:%M) pilot queue done"
