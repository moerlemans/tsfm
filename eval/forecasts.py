"""The single long-format forecast table every metric and figure is computed from.

Columns: model, task, station, origin, lead, q01 ... q99 (21 quantiles), y.
"""

import numpy as np
import pandas as pd

QUANTILES = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
             0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]
QCOLS = [f"q{round(q * 100):02d}" for q in QUANTILES]


def to_frame(model: str, task: str, station: int, origin, q: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """q (H, 21), y (H,) -> rows with lead = 1..H hours."""
    df = pd.DataFrame(q, columns=QCOLS)
    df.insert(0, "lead", np.arange(1, len(y) + 1))
    df.insert(0, "origin", origin)
    df.insert(0, "station", station)
    df.insert(0, "task", task)
    df.insert(0, "model", model)
    df["y"] = y
    return df


def to_frame_batch(model: str, task: str, stations, origins, q: np.ndarray, y: np.ndarray) -> pd.DataFrame:
    """q (n, H, 21), y (n, H), stations/origins (n,) -> long rows with lead = 1..H."""
    n, H, _ = q.shape
    df = pd.DataFrame(q.reshape(n * H, -1), columns=QCOLS)
    df.insert(0, "lead", np.tile(np.arange(1, H + 1), n))
    df.insert(0, "origin", np.repeat(np.asarray(origins), H))
    df.insert(0, "station", np.repeat(np.asarray(stations), H))
    df.insert(0, "task", task)
    df.insert(0, "model", model)
    df["y"] = y.reshape(-1)
    return df
