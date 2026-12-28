"""Smoke test of a runner adapter on synthetic tasks: shapes, a sane forecast, CPU timing.

    PYTHONPATH=. ~/.venvs/tsfm-chronos2/bin/python -m baselines.tsfm_runners.smoke chronos2
"""

import importlib
import sys
import time

import numpy as np

from baselines.tsfm_runners.common import map_quantiles
from model.roles import FUTURE, PAST, TARGET

CTX, H = 1024, 48


def fake(task: str, seed: int):
    rng = np.random.default_rng(seed)
    t = np.arange(CTX + H)
    base = 10 + 5 * np.sin(2 * np.pi * (t + rng.integers(24)) / 24)
    rows, roles = [], []
    n_t, n_p, n_f = {"T1": (1, 0, 0), "T2": (1, 0, 6), "T3": (1, 7, 6), "T4": (3, 9, 6)}[task]
    for i in range(n_t):
        rows.append(base + rng.normal(scale=0.5, size=len(t))); roles.append(TARGET)
    for i in range(n_f):
        rows.append(np.sin(2 * np.pi * t / [24, 24, 8766, 8766, 24, 24][i] + i)); roles.append(FUTURE)
    for i in range(n_p):
        rows.append(rng.normal(size=len(t)).cumsum()); roles.append(PAST)
    x = np.stack(rows).astype(np.float32)
    roles = np.array(roles)
    y = x[roles == TARGET, CTX:].copy()
    x[(roles == TARGET) | (roles == PAST), CTX:] = np.nan
    return x, roles, [f"v{i}" for i in range(len(roles))], y


if __name__ == "__main__":
    name = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    mod = importlib.import_module(f"baselines.tsfm_runners.{name}.run")
    for task in ("T1", "T2", "T3", "T4"):
        built = [fake(task, s) for s in range(8)]
        t0 = time.time()
        q, levels = mod.forecast(built, CTX, H)
        dt = time.time() - t0
        q21 = map_quantiles(np.asarray(q), levels)
        y = np.stack([b[3][0] for b in built])
        mae = np.abs(q21[..., 10] - y).mean()
        mono = (np.diff(q21, axis=-1) >= -1e-4).all()
        print(f"{name} {task}: q {np.shape(q)} levels {len(levels)} -> {q21.shape}, MAE {mae:.2f} (noise 0.5), "
              f"monotone {mono}, {dt / len(built):.2f} s/forecast", flush=True)
