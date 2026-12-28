"""Per-window LightGBM for the context-window benchmark (scripts/context_sweep.sh).

Each forecast is (x_context, y_context, x_test) -> y_test, exactly the inputs the TSFMs get from
`data_knmi.tasks.build`: one LightGBM is trained per forecast on that window only (no KNMI history beyond
it), then predicts the next 48 h of the station's temperature.

Training rows: every pseudo-origin t inside the window and lead h = 1..48 with t + h still inside the
context (direct multi-horizon, lead as a feature), label T(t + h) - T(t), as in the global baseline.
Features, built from the window by role (mirroring baselines/lgbm.py where the window allows it):
  - station temperature relative to T_t: lags 1,2,3,6,12,18,24 (and 36,48,72,168 when the window is long
    enough; NaN before the window start), 24 h mean/min/max (and std), the seasonal-naive value for the target hour
  - T4 neighbours' temperature minus T_t, past-only covariates as values; each with its 3 h tendency
  - known-future covariates at t + h and at t, except day of year (a trend inside one window)
  - lead h
Point forecast: a model fit on the whole window. Quantiles: split-conformal spread, like the global baseline:
a second model fit on the first 80% of pseudo-origins (in time), per-lead-bucket quantiles of its residuals on
the last 20%, centred on their median, added to the point forecast. (An earlier version with level features,
day of year and no refit was worse than persistence at 1-6 h.)
Full windows: every pseudo-origin in the context is a training row (no thinning).

    PYTHONPATH=. ~/.venvs/tsfm/bin/python -m baselines.lgbm_window --task T4 --stride-days 8 --context 512 --tag @C512
"""

import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from baselines.tsfm_runners.common import run
from eval.forecasts import QUANTILES
from model.roles import FUTURE, TARGET

T_LAGS = [0, 1, 2, 3, 6, 12, 18, 24, 36, 48, 72, 168]
BUCKETS = [(1, 6), (7, 12), (13, 24), (25, 48)]
MAX_ROWS = int(os.environ.get("LGBM_WINDOW_MAX_ROWS", 0))  # 0 = full window, every pseudo-origin
PARAMS = dict(objective="l1", learning_rate=0.05, n_estimators=300, num_leaves=15, min_data_in_leaf=20,
              bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.8, num_threads=int(os.environ.get("LGBM_THREADS", 2)),
              verbose=-1)


def _rolling(v, w, how):
    return getattr(pd.Series(v).rolling(w, min_periods=w // 2), how)().to_numpy()


def _ffill(v):
    v = v.copy()
    idx = np.where(np.isfinite(v), np.arange(len(v)), 0)
    np.maximum.accumulate(idx, out=idx)
    v = v[idx]
    return v


def window_features(x, roles, context, t, h, names=None):
    """x (C, context + H) as built; t: pseudo-origin index array, h: lead array (same length).

    Every temperature-like feature is relative to the station's temperature at the pseudo-origin (T_t), and
    day-of-year signals are left out: inside one window, absolute levels and day of year are trends that a
    tree cannot extrapolate (with them, an earlier version was worse than persistence at 1-6 h). Hour-of-day/solar covariates
    and past-only weather (dewpoint, pressure, wind, ...) stay as values."""
    T = _ffill(x[0, :context])
    Tt = T[t]
    lags = [l for l in T_LAGS if 0 < l < context // 2]
    cols = []
    for l in lags:
        i = t - l
        cols.append(np.where(i >= 0, T[np.clip(i, 0, None)], np.nan) - Tt)
    stats = [_rolling(x[0, :context], 24, f) for f in ("mean", "std", "min", "max")]
    cols += [stats[0][t] - Tt, stats[1][t], stats[2][t] - Tt, stats[3][t] - Tt]
    sn = t + h - 24 * np.ceil(h / 24).astype(int)  # same hour, last observed day
    cols.append(np.where(sn >= 0, T[np.clip(sn, 0, None)], np.nan) - Tt)
    for c in range(1, x.shape[0]):
        if names is not None and "doy" in names[c]:
            continue
        if roles[c] == FUTURE:
            cols += [x[c, t + h], x[c, t]]
        else:
            v = _ffill(x[c, :context])
            lvl = v[t] - Tt if roles[c] == TARGET else v[t]  # neighbour temperature: difference to own T_t
            cols += [lvl, np.where(t >= 3, v[t] - v[np.clip(t - 3, 0, None)], np.nan)]
    cols.append(h.astype(np.float32))
    return np.stack(cols, 1).astype(np.float32), Tt


def forecast_one(x, roles, context, horizon, names=None):
    T = x[0, :context]
    t0 = 24
    hs, ts = [], []
    n_orig = max(0, context - 1 - t0)
    stride = max(1, int(np.ceil(n_orig * horizon / MAX_ROWS))) if MAX_ROWS else 1
    for h in range(1, horizon + 1):
        t = np.arange(t0, context - h, stride)
        ts.append(t); hs.append(np.full(len(t), h))
    t, h = np.concatenate(ts), np.concatenate(hs)
    y = T[t + h] - _ffill(T)[t]
    ok = np.isfinite(y)
    t, h, y = t[ok], h[ok], y[ok]
    if len(t) < 200 or (t > np.quantile(t, 0.8)).sum() < 20:
        # (almost) no observed temperature in the window (station outage): no model can be fitted. NaN rows
        # are dropped from scoring for every model (common rows), so this does not favour anyone.
        return np.full((horizon, len(QUANTILES)), np.nan, np.float32)
    cut = np.quantile(t, 0.8)
    fit, cal = t <= cut, t > cut
    X, _ = window_features(x, roles, context, t, h, names)
    p = dict(PARAMS); n_trees = p.pop("n_estimators")
    m = lgb.train(p, lgb.Dataset(X[fit], y[fit]), num_boost_round=n_trees)
    res = y[cal] - m.predict(X[cal])
    hq = np.arange(1, horizon + 1)
    Xq, base = window_features(x, roles, context, np.full(horizon, context - 1), hq, names)
    m = lgb.train(p, lgb.Dataset(X, y), num_boost_round=n_trees)  # point model on the whole window
    point = m.predict(Xq) + base
    q = np.empty((horizon, len(QUANTILES)), np.float32)
    for lo, hi in BUCKETS:
        sel = (h[cal] >= lo) & (h[cal] <= hi)
        r = res[sel] if sel.sum() >= 20 else res
        k = (hq >= lo) & (hq <= hi)
        # residual spread centred on its median: the point model is refit on the whole window, so the 80%
        # model's median residual is a level shift that does not apply to it (adding it cost 10-20% MAE)
        q[k] = point[k, None] + (np.quantile(r, QUANTILES) - np.median(r))[None]
    return q


def forecast(built, context, horizon):
    for _, roles, _, _ in built:
        assert roles[0] == TARGET
    return np.stack([forecast_one(x, roles, context, horizon, names) for x, roles, names, _ in built]), QUANTILES


if __name__ == "__main__":
    run("lgbm-window", forecast, default_batch=16)
