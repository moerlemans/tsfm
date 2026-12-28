"""Shared driver for the big-TSFM baselines. Each model has a tiny adapter in its own folder and its
own venv (CPU torch; a separate *-gpu venv with CUDA torch when TSFM_DEVICE=cuda). Run from the repo root, e.g.

    PYTHONPATH=. ~/.venvs/tsfm-chronos2/bin/python -m baselines.tsfm_runners.chronos2.run --task T3

Every model gets exactly the inputs of `data_knmi.tasks.build` (same context length, same covariates
per task). An adapter receives a list of built tasks and returns (B, horizon, Q_model) quantiles for
the first target row (the station itself) plus its quantile levels; we map them to our 21 levels.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from data_knmi.load import KNMI
from data_knmi.tasks import TEST_YEARS, build, origins
from eval.forecasts import QUANTILES, to_frame_batch
from model.roles import FUTURE, PAST, TARGET
from train.config import runs_dir

DEVICE = os.environ.get("TSFM_DEVICE", "cpu")  # "cuda" only from the *-gpu envs


def split_roles(x: np.ndarray, roles: np.ndarray, context: int):
    """x (C, T+H) from tasks.build -> targets (V, T), past-only (P, T), known-future (F, T+H)."""
    return x[roles == TARGET, :context], x[roles == PAST, :context], x[roles == FUTURE]


def map_quantiles(q: np.ndarray, levels, out_levels=QUANTILES) -> np.ndarray:
    """(..., Q_model) at `levels` -> (..., 21). Inside the model's range: linear interpolation.
    Outside (e.g. TimesFM's 0.1-0.9 only): normal-shaped tails, scaled per side by the outermost
    model quantile's distance to the median."""
    levels = np.asarray(levels, float)
    q = np.sort(q, axis=-1)
    out = np.empty(q.shape[:-1] + (len(out_levels),), dtype=np.float32)
    med = np.apply_along_axis(lambda r: np.interp(0.5, levels, r), -1, q)
    lo_s = (med - q[..., 0]) / -norm.ppf(levels[0])
    hi_s = (q[..., -1] - med) / norm.ppf(levels[-1])
    for j, p in enumerate(out_levels):
        if p < levels[0]:
            out[..., j] = med + lo_s * norm.ppf(p)
        elif p > levels[-1]:
            out[..., j] = med + hi_s * norm.ppf(p)
        else:
            out[..., j] = np.apply_along_axis(lambda r: np.interp(p, levels, r), -1, q)
    return out


def forecast_grouped(forecast_fn, built, context, horizon):
    """Absent sensors are dropped per window, so variate counts can differ within a batch: call the model
    once per distinct role layout (adapters stack arrays) and restore the original order."""
    groups: dict = {}
    for i, b in enumerate(built):
        groups.setdefault(tuple(b[1]), []).append(i)
    q_all, levels = [None] * len(built), None
    for idx in groups.values():
        q, levels = forecast_fn([built[i] for i in idx], context, horizon)
        for j, i in enumerate(idx):
            q_all[i] = np.asarray(q[j])
    return np.stack(q_all), levels


def run(name: str, forecast_fn, default_batch: int = 32):
    """forecast_fn(built: list[(x, roles, names, y)], context, horizon) -> (q (B, H, Qm), levels)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="T1")
    ap.add_argument("--years", type=int, nargs=2, default=TEST_YEARS)
    ap.add_argument("--stations", type=int, nargs="*", default=None)
    ap.add_argument("--stride-days", type=int, default=1)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--batch", type=int, default=default_batch)
    ap.add_argument("--limit", type=int, default=None, help="only the first N origins (timing runs)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--tag", default="", help="appended to the model name, e.g. @C512 for the context sweep")
    a = ap.parse_args()
    name = name + a.tag

    d = KNMI()
    stations = a.stations or d.stations
    orgs = origins(d.index, a.years, stride_days=a.stride_days)[: a.limit]
    out = a.out or runs_dir() / "forecasts" / f"{name}__{a.task}__{a.years[0]}-{a.years[1]}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_parquet(out) if out.exists() else None
    frames = [done] if done is not None else []
    t0, n = time.time(), 0
    have = done.groupby("station").origin.agg(lambda o: set(pd.DatetimeIndex(o))) if done is not None else {}
    for s in stations:
        todo = [o for o in orgs if pd.Timestamp(o) not in have.get(s, ())]  # resume per (station, origin)
        if not todo:
            continue
        for i in range(0, len(todo), a.batch):
            ob = todo[i : i + a.batch]
            built = [build(a.task, s, o, d, a.context, a.horizon) for o in ob]
            q, levels = forecast_grouped(forecast_fn, built, a.context, a.horizon)
            y = np.stack([b[3][0] for b in built])
            frames.append(to_frame_batch(name, a.task, [s] * len(ob), ob, map_quantiles(np.asarray(q), levels), y))
            n += len(ob)
        tmp = out.with_suffix(".tmp")
        pd.concat(frames).to_parquet(tmp, index=False)
        os.replace(tmp, out)  # atomic: a kill mid-write never corrupts finished stations
        print(f"{name} {a.task} station {s}: {n} forecasts, {n / (time.time() - t0):.2f}/s", flush=True)
    print(f"-> {out}")
