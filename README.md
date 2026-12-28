# Pretrained forecasters meet my laptop GPU

Code for the blog post [*Pretrained forecasters meet my laptop GPU: a perspective with limited compute*](https://moerlemans.github.io/2026/12/28/pretrained-forecasters.html).

- Five big time series foundation models (Chronos-2, TimesFM-3, Timestral-209M, Timestral-5M, t0), zero-shot,
  against LightGBM and three rules of thumb, on hourly temperature at 32 KNMI stations (test years 2024–2025).
- A 5M-parameter TSFM trained on **synthetic data only** on a 4 GB laptop GPU (Quadro T1000) in about 36 hours.
- A context-window experiment in which every model gets exactly the same last *N* hours.

The numbers behind the post are in `results/blog/*.csv`; the figure scripts are in `plots/`.

## Setup

```bash
source env.sh   # venv in ~/.venvs/tsfm, data in $TSFM_DATA (~/data/tsfm), runs in $TSFM_RUNS (~/runs/tsfm)
uv sync         # torch 2.5.1 from the CUDA 12.1 wheel index
CUDA_VISIBLE_DEVICES= uv run pytest -q   # CPU tests: causality, masks, normalisation leakage, quantiles, loss
```

Each big TSFM runs in its own environment (they need other torch versions), e.g. for Chronos-2:

```bash
cd baselines/tsfm_runners/chronos2 && UV_PROJECT_ENVIRONMENT=$HOME/.venvs/tsfm-chronos2 uv sync
```

The runners use the CPU by default; `TSFM_DEVICE=cuda` with a CUDA torch build in the env runs them on the GPU
(`scripts/` expects those envs at `~/.venvs/tsfm-<model>-gpu`).

## Reproduce

```bash
# 1. data: download and clean the KNMI hourly observations
uv run python -m data_knmi.download && uv run python -m data_knmi.clean

# 2. train our model on synthetic data (resumes from $TSFM_RUNS/<name>/last.pt)
uv run python -m priors.gp_pool --out $TSFM_DATA/gp_pool    # pre-generate the Gaussian-process pool
uv run python -m train.loop configs/main.yaml               # configs/pilot.yaml for the small pilots

# 3. forecasts on the test years, one parquet per model and task in $TSFM_RUNS/forecasts/<model>__<task>__2024-2025.parquet
#    (T1 every origin, T2/T3 every 4th day, T4 every 8th day; shown for T4, the other tasks alike)
uv run python -m eval.run_knmi --task T1 --years 2024 2025 --models persistence seasonal_naive climatology \
    --out $TSFM_RUNS/forecasts/references__T1__2024-2025.parquet
uv run python -m eval.run_knmi --task T4 --stride-days 8 --years 2024 2025 --device cuda \
    --models ours:$TSFM_RUNS/main/step_0088000.pt --name ours-5M --out $TSFM_RUNS/forecasts/ours-5M__T4__2024-2025.parquet
uv run --extra lgbm python -m baselines.lgbm --task T4
PYTHONPATH=. ~/.venvs/tsfm-chronos2/bin/python -m baselines.tsfm_runners.chronos2.run \
    --task T4 --years 2024 2025 --stride-days 8   # same for timesfm3, t0, timestral (--size 5M / 209M)
bash scripts/context_sweep.sh gpu $TSFM_RUNS/main/step_0088000.pt && bash scripts/context_sweep.sh cpu

# 4. scores, significance tests and figures
uv run python -m eval.report --stride-days 8 --vs lightgbm $TSFM_RUNS/forecasts/*__T4__2024-2025.parquet
PYTHONPATH=. uv run python -m plots.blog_numbers && PYTHONPATH=. uv run python -m plots.fig_results
```

Tasks: T1 temperature only, T2 + calendar and sun, T3 + the station's own weather, T4 + the 6 nearest stations.
`scripts/` holds the queues that ran these steps back to back on one laptop. `final_ckpt_queue.sh` produced our
model's numbers in the post; `select_queue.sh` and `final_queue.sh` belong to an earlier checkpoint selection on
the validation years that the post does not use (only the Chronos-2 part of `final_queue.sh`'s context sweep is used).

## Layout

```
configs/     pilot.yaml, main.yaml, test.yaml (`_base:` inheritance, dotted overrides on the command line)
model/       patch embedding, time and cross-series attention with role masks, causal normalisation, quantile head
priors/      the synthetic data generator: univariate families, multivariate groups, roles, augmentation
train/       training loop, schedule, benchmarks
data_knmi/   KNMI download and cleaning, stations, solar position, tasks T1–T4
baselines/   rules of thumb, LightGBM (global and window-only), big-TSFM runners (one env each)
eval/        forecast table, metrics (MAE, CRPS, coverage), paired tests (block bootstrap, Diebold–Mariano)
plots/       one script per blog figure
scripts/     run queues
results/     score tables behind the blog
tests/
```

## License

MIT, see `LICENSE`.
