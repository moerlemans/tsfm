# source env.sh  -- keeps the venv, data and runs on a fast local filesystem (under WSL: not on /mnt/c)
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/tsfm"
export UV_LINK_MODE=copy
export TSFM_DATA="$HOME/data/tsfm"     # KNMI raw/clean data, GP pool shards
export TSFM_RUNS="$HOME/runs/tsfm"     # checkpoints, tensorboard logs, forecasts parquet
