"""Run models on a KNMI task and append to the forecast table.

    uv run python -m eval.run_knmi --task T1 --models seasonal_naive persistence climatology ours:$TSFM_RUNS/pilot/last.pt
    --years 2022 2023 (default: validation years; the test years only for the final numbers)
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from baselines import climatology, naive
from data_knmi.load import KNMI
from data_knmi.tasks import VAL_YEARS, build, origins
from eval.forecasts import QUANTILES, to_frame_batch
from model.tsfm import build_model
from train.config import runs_dir

TRAIN_YEARS = (2005, 2021)


def residual_quantiles(d: KNMI, stn: int, method, horizon: int, stride_days: int = 3) -> np.ndarray:
    """Quantiles of (y - point forecast) per lead on train-year origins -> (H, Q)."""
    errs = []
    for o in origins(d.index, TRAIN_YEARS, stride_days=stride_days):
        p = d.pos(o)
        if p < 200:
            continue
        ctx, y = d.values[stn]["T"][p - 199 : p + 1], d.values[stn]["T"][p + 1 : p + horizon + 1]
        if np.isnan(ctx[-25:]).any():
            continue
        errs.append(y - method(ctx, horizon))
    return np.nanquantile(np.stack(errs), QUANTILES, axis=0).T


def run_naive(name, d, task, stations, orgs, horizon):
    method = {"persistence": naive.persistence, "seasonal_naive": naive.seasonal_naive}[name]
    frames = []
    for s in stations:
        rq = residual_quantiles(d, s, method, horizon)
        qs, ys = [], []
        for o in orgs:
            p = d.pos(o)
            ctx = d.values[s]["T"][p - 199 : p + 1]
            qs.append(naive.add_quantiles(method(ctx, horizon), rq))
            ys.append(d.values[s]["T"][p + 1 : p + horizon + 1])
        frames.append(to_frame_batch(name, task, [s] * len(orgs), orgs, np.stack(qs), np.stack(ys)))
    return pd.concat(frames)


def run_climatology(d, task, stations, orgs, horizon):
    frames = []
    for s in stations:
        table = climatology.fit(pd.Series(d.values[s]["T"], index=d.index), TRAIN_YEARS)
        qs, ys = [], []
        for o in orgs:
            p = d.pos(o)
            qs.append(climatology.predict(table, d.index[p + 1 : p + horizon + 1]))
            ys.append(d.values[s]["T"][p + 1 : p + horizon + 1])
        frames.append(to_frame_batch("climatology", task, [s] * len(orgs), orgs, np.stack(qs), np.stack(ys)))
    return pd.concat(frames)


@torch.no_grad()
def run_ours(ckpt: Path, d, task, stations, orgs, horizon, context, device, batch=64, name=None):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = build_model(ck["cfg"]["model"]).to(device).eval()
    model.load_state_dict(ck["model"])
    name = name or f"ours:{ck['cfg']['name']}@{ck['step']}"
    frames = []
    for s in stations:
        for i in range(0, len(orgs), batch):
            ob = orgs[i : i + batch]
            built = [build(task, s, o, d, context, horizon) for o in ob]
            # absent sensors are dropped per window, so variate layouts can differ: one call per layout
            q = np.empty((len(ob), horizon, len(QUANTILES)), np.float32)
            groups = {}
            for j, b in enumerate(built):
                groups.setdefault(tuple(b[1]), []).append(j)
            for idx in groups.values():
                x = torch.from_numpy(np.stack([built[j][0] for j in idx])).to(device)
                roles = torch.from_numpy(np.stack([built[j][1] for j in idx])).to(device)
                qg = model.predict(x, roles, context_len=context, horizon=horizon)  # (b * n_targets, H, Q)
                q[idx] = qg.view(len(idx), -1, horizon, qg.shape[-1])[:, 0].cpu().numpy()  # station = target 0
            y = np.stack([b[3][0] for b in built])
            frames.append(to_frame_batch(name, task, [s] * len(ob), ob, q, y))
    return pd.concat(frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="T1")
    ap.add_argument("--models", nargs="+", default=["persistence", "seasonal_naive", "climatology"])
    ap.add_argument("--years", type=int, nargs=2, default=VAL_YEARS)
    ap.add_argument("--stations", type=int, nargs="*", default=None)
    ap.add_argument("--stride-days", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=48)
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--name", default=None, help="model name for ours (default ours:<run>@<step>); context sweep")
    a = ap.parse_args()
    d = KNMI()
    stations = a.stations or d.stations
    orgs = origins(d.index, a.years, stride_days=a.stride_days)
    out = a.out or runs_dir() / "forecasts" / f"{a.task}_{a.years[0]}-{a.years[1]}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{a.task}: {len(stations)} stations x {len(orgs)} origins")
    for m in a.models:
        if m.startswith("ours:"):
            df = run_ours(Path(m[5:]), d, a.task, stations, orgs, a.horizon, a.context, a.device, name=a.name)
        elif m == "climatology":
            df = run_climatology(d, a.task, stations, orgs, a.horizon)
        else:
            df = run_naive(m, d, a.task, stations, orgs, a.horizon)
        if out.exists():
            old = pd.read_parquet(out)
            old = old[~((old.model == df.model.iloc[0]) & (old.task == a.task))]
            df = pd.concat([old, df])
        df.to_parquet(out, index=False)
        print(f"  {m}: {len(df)} rows -> {out}")


if __name__ == "__main__":
    main()
