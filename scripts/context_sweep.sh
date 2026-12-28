#!/usr/bin/env bash
# Context-window benchmark on T4, test 2024-25, every 8th day; contexts 168/512/1024/2048/8192 h.
# Same window for every model: (x_context, y_context, x_test) -> y_test.
#   gpu part: Chronos-2 and our model      bash scripts/context_sweep.sh gpu <ckpt>
#   cpu part: per-window LightGBM (P procs) bash scripts/context_sweep.sh cpu [P]
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH=.
OUT=$TSFM_RUNS/forecasts/context
LOGS=$TSFM_RUNS/logs
mkdir -p "$OUT"
CTX="168 512 1024 2048 8192"
COMMON="--task T4 --stride-days 8 --years 2024 2025"
case $1 in
gpu)
  CKPT=$2
  for C in $CTX; do
    B=$(( C >= 8192 ? 4 : (C >= 2048 ? 8 : 16) ))
    echo "== $(date +%H:%M) chronos-2 C=$C"
    TSFM_DEVICE=cuda ~/.venvs/tsfm-chronos2-gpu/bin/python -m baselines.tsfm_runners.chronos2.run $COMMON \
      --context $C --batch $B --tag @C$C --out $OUT/chronos-2@C$C.parquet >> $LOGS/context_chronos2.log 2>&1
    echo "== $(date +%H:%M) ours C=$C"
    $HOME/.venvs/tsfm/bin/python -m eval.run_knmi $COMMON --context $C --device cuda --models ours:$CKPT \
      --name ours@C$C --out $OUT/ours@C$C.parquet >> $LOGS/context_ours.log 2>&1
  done ;;
cpu)
  # Full windows (no thinning of pseudo-origins). Long contexts are split into station chunks (separate files) so they
  # run in parallel: measured ~1.5 s/fc at 168 h, 12.5 s/fc at 2048 h, 50 s/fc at 8192 h (2 threads each).
  P=${2:-5}
  STN=$($HOME/.venvs/tsfm/bin/python -c "from data_knmi.load import KNMI; print(*KNMI().stations)")
  jobs() {
    for C in 168 512 1024 2048 8192; do
      K=$(( C >= 8192 ? 16 : (C >= 2048 ? 8 : (C >= 1024 ? 4 : 2)) ))
      for k in $(seq 0 $((K - 1))); do
        part=$(echo $STN | tr ' ' '\n' | awk -v K=$K -v k=$k '(NR-1)%K==k' | paste -sd' ')
        echo "$C $k $part"
      done
    done
  }
  jobs | xargs -P $P -L 1 sh -c 'C=$0; k=$1; shift 1; LGBM_THREADS=2 CUDA_VISIBLE_DEVICES= nice -n 10 \
    '"$HOME"'/.venvs/tsfm/bin/python -m baselines.lgbm_window '"$COMMON"' --context $C --tag @C$C --stations "$@" \
    --out '"$OUT"'/lgbm-window@C${C}__part$k.parquet >> '"$LOGS"'/context_lgbm_C${C}_$k.log 2>&1 && echo "== lgbm C=$C part $k done"' ;;
esac
echo "== $(date +%H:%M) context sweep $1 done"
