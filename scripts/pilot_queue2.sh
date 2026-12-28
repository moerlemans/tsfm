#!/usr/bin/env bash
# Pilot 3b: phase-3 pilot on the fixed covariate prior (pilot 2 ignored covariates).
# Tests covariates (T2/T3 vs T1) and neighbours (T4) in one run, plus the synthetic covariate probe.
set -euo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH=.
PY=$HOME/.venvs/tsfm/bin/python
LOGS=$TSFM_RUNS/logs
VAL=$TSFM_RUNS/forecasts/val
name=pilot3b
echo "== $(date +%H:%M) train $name"
$PY -m train.loop configs/pilot.yaml name=$name train.steps=8000 "prior.length=[256,2048]" prior.phase=3 \
  "prior.n_variates=[1,32]" prior.p_univariate=0.25 prior.p_weather=0.3 > "$LOGS/$name.log" 2>&1
echo "== $(date +%H:%M) probe $name"
CUDA_VISIBLE_DEVICES= $PY scripts/cov_probe.py $TSFM_RUNS/$name/last.pt > "$LOGS/$name.probe.log" 2>&1
for t in T1 T2 T3; do
  echo "== $(date +%H:%M) eval $name $t"
  $PY -m eval.run_knmi --task $t --stride-days 4 --device cuda --models ours:$TSFM_RUNS/$name/last.pt \
    --out "$VAL/${name}__$t.parquet" >> "$LOGS/$name.eval.log" 2>&1
done
echo "== $(date +%H:%M) eval $name T4"
$PY -m eval.run_knmi --task T4 --stride-days 8 --device cuda --models ours:$TSFM_RUNS/$name/last.pt \
  --out "$VAL/${name}__T4.parquet" >> "$LOGS/$name.eval.log" 2>&1
echo "== $(date +%H:%M) pilot queue2 done"
