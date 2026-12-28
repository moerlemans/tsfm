#!/usr/bin/env bash
# No checkpoint selection on KNMI data: use the final checkpoint of the fixed training budget
# (step 88,000) and redo every test evaluation of our model: T1-T4 on the same grids as before, and the
# context sweep (ours only). These are the numbers in the post. The previous files (step 67,903, chosen on
# KNMI 2022-23 by scripts/select_queue.sh, written by scripts/final_queue.sh) are moved aside.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH=.
PY=$HOME/.venvs/tsfm/bin/python
CKPT=$TSFM_RUNS/main/step_0088000.pt
F=$TSFM_RUNS/forecasts
OLD=$F/_ours_step67903
mkdir -p $OLD/context
mv $F/ours-5M__T?__2024-2025.parquet $OLD/ 2>/dev/null || true
mv $F/context/ours@C*.parquet $OLD/context/ 2>/dev/null || true
for spec in T1:1 T2:4 T3:4 T4:8; do
  t=${spec%:*}; s=${spec#*:}
  echo "== $(date +%H:%M) test ours (final ckpt) $t"
  $PY -m eval.run_knmi --task $t --stride-days $s --years 2024 2025 --device cuda --models ours:$CKPT \
    --name ours-5M --out $F/ours-5M__${t}__2024-2025.parquet >> $TSFM_RUNS/logs/final_ckpt.log 2>&1
done
for C in 168 512 1024 2048 8192; do
  echo "== $(date +%H:%M) ours C=$C"
  $PY -m eval.run_knmi --task T4 --stride-days 8 --years 2024 2025 --context $C --device cuda --models ours:$CKPT \
    --name ours@C$C --out $F/context/ours@C$C.parquet >> $TSFM_RUNS/logs/final_ckpt.log 2>&1
done
echo "== $(date +%H:%M) final ckpt queue done"
