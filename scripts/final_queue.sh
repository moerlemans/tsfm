#!/usr/bin/env bash
# Superseded for our model by scripts/final_ckpt_queue.sh (the post uses the final checkpoint, step 88,000);
# the Chronos-2 context-sweep results in the post come from this run.
# Our checkpoint chosen on validation (step 67,903) on the test years (same grids as the big TSFMs:
# T1 every origin, T2/T3 every 4th day, T4 every 8th day), then the context sweep (Chronos-2 + ours).
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH=.
PY=$HOME/.venvs/tsfm/bin/python
CKPT=$TSFM_RUNS/main/step_0067903.pt
F=$TSFM_RUNS/forecasts
for spec in T1:1 T2:4 T3:4 T4:8; do
  t=${spec%:*}; s=${spec#*:}
  echo "== $(date +%H:%M) test ours $t"
  $PY -m eval.run_knmi --task $t --stride-days $s --years 2024 2025 --device cuda --models ours:$CKPT \
    --name ours-5M --out $F/ours-5M__${t}__2024-2025.parquet >> $TSFM_RUNS/logs/final_test.log 2>&1
done
bash scripts/context_sweep.sh gpu $CKPT
echo "== $(date +%H:%M) final queue done"
