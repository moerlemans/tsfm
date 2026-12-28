"""T1-T4 task builders. Every task is the same model with different inputs.

For each (station, origin) we build x (C, context + horizon) and roles (C,):
  T1: target temperature only
  T2: + known-future calendar/solar covariates
  T3: + same-station past-only weather (TD, P, u, v, N, Q, U)
  T4: temperature at the station + its distance-nearest neighbours as targets, + neighbour pressure (past-only)
Targets and past-only covariates are NaN after the origin (no leakage); only known-future rows are filled.
The origin is the last observed timestamp; lead h is origin + h hours.
"""

import numpy as np
import pandas as pd

from data_knmi.load import KNMI
from model.roles import FUTURE, PAST, TARGET

LOCAL_VARS = ["TD", "P", "u", "v", "N", "Q", "U"]
TASKS = ("T1", "T2", "T3", "T4")
VAL_YEARS, TEST_YEARS = (2022, 2023), (2024, 2025)


def origins(index: pd.DatetimeIndex, years, hours=(0, 12), stride_days: int = 1) -> pd.DatetimeIndex:
    """00 and 12 UTC in the given years, every stride_days days."""
    o = index[(index.year >= years[0]) & (index.year <= years[1]) & index.hour.isin(hours) & (index.minute == 0)]
    days = (o.normalize() - o[0].normalize()).days
    return o[days % stride_days == 0]


def build(task: str, stn: int, origin: pd.Timestamp, d: KNMI, context: int = 1024, horizon: int = 48):
    """Returns x (C, context + horizon) float32 with NaN, roles (C,), names, y (n_targets, horizon)."""
    p = d.pos(origin)
    a, b = p - context + 1, p + horizon + 1
    rows, roles, names, ys = [], [], [], []

    def add_causal(v: np.ndarray, role, name):
        v = v[a:b].copy()
        y = v[context:].copy()
        v[context:] = np.nan
        if role == PAST and np.isnan(v[:context]).all():
            return  # sensor absent in this window (e.g. P/N at 10-13 stations): no fake all-NaN input
        rows.append(v); roles.append(role); names.append(name)
        if role == TARGET:
            ys.append(y)

    targets = [stn] + (d.nbrs[stn] if task == "T4" else [])
    for s in targets:
        add_causal(d.values[s]["T"], TARGET, f"T@{s}")
    if task != "T1":
        for name, v in zip(d.future_names, d.future[stn]):
            rows.append(v[a:b]); roles.append(FUTURE); names.append(name)
    if task in ("T3", "T4"):
        for c in LOCAL_VARS:
            if c in d.values[stn]:
                add_causal(d.values[stn][c], PAST, f"{c}@{stn}")
    if task == "T4":
        for s in d.nbrs[stn]:
            add_causal(d.values[s]["P"], PAST, f"P@{s}")
    return np.stack(rows), np.array(roles), names, np.stack(ys)
