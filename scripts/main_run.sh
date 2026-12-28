#!/usr/bin/env bash
# The main run (configs/main.yaml). Restarts from last.pt after a crash (resume is automatic),
# never after instability (that is a restart from scratch at a lower lr, by hand, in a new run dir).
#   nohup bash scripts/main_run.sh >> ~/runs/tsfm/logs/main_run.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONPATH=.
PY=$HOME/.venvs/tsfm/bin/python
RUN=${TSFM_RUN_NAME:-main}
for attempt in 1 2 3 4 5 6; do
  echo "== $(date '+%F %H:%M') start $RUN attempt $attempt"
  $PY -m train.loop configs/main.yaml name=$RUN "$@" >> "$TSFM_RUNS/logs/$RUN.log" 2>&1 && { echo "== $(date '+%F %H:%M') $RUN done"; exit 0; }
  echo "== $(date '+%F %H:%M') $RUN exited with $?; restarting from last.pt in 60 s"
  sleep 60
done
echo "== $(date '+%F %H:%M') $RUN gave up after 6 attempts"; exit 1
