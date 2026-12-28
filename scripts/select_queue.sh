#!/usr/bin/env bash
# Superseded: the post uses the final checkpoint (scripts/final_ckpt_queue.sh), no selection on KNMI data.
# Checkpoint choice on validation 2022-23: late snapshots on T1 (every 4th day); final on T2-T4.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH=.
PY=$HOME/.venvs/tsfm/bin/python
VAL=$TSFM_RUNS/forecasts/val
ev() {  # step task stride
  echo "== $(date +%H:%M) eval main@$1 $2"
  $PY -m eval.run_knmi --task $2 --stride-days $3 --device cuda --models ours:$TSFM_RUNS/main/step_$1.pt \
    --out $VAL/main@$1__$2.parquet >> $TSFM_RUNS/logs/main.select.log 2>&1
}
for s in 0088000 0083489 0067903; do ev $s T1 4; done
for t in T2 T3; do ev 0088000 $t 4; done
ev 0088000 T4 8
echo "== $(date +%H:%M) select queue done"
