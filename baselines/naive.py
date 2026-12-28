"""Skill references: persistence and 24 h seasonal naive, as quantile forecasts.

Point forecasts get quantiles from empirical errors of the same method in the train years
(per lead), so CRPS is comparable. Pass residual_quantiles=None for a degenerate (point) forecast.
"""

import numpy as np


def persistence(ctx: np.ndarray, horizon: int) -> np.ndarray:
    last = ctx[~np.isnan(ctx)][-1] if np.isfinite(ctx).any() else np.nan
    return np.full(horizon, last)


def seasonal_naive(ctx: np.ndarray, horizon: int, season: int = 24, max_back: int = 7) -> np.ndarray:
    """y_hat(T + h) = y(T + h - season * k) for the smallest k >= ceil(h / season) whose value is
    observed (up to max_back seasons back); persistence if none is."""
    h = np.arange(1, horizon + 1)
    out = np.full(horizon, np.nan)
    for k in range(0, max_back):
        idx = len(ctx) - 1 + h - season * (np.ceil(h / season).astype(int) + k)
        ok = (idx >= 0) & np.isnan(out)
        vals = np.where(ok, ctx[np.clip(idx, 0, None)], np.nan)
        out = np.where(np.isnan(out), vals, out)
    return np.where(np.isnan(out), persistence(ctx, horizon), out)


def add_quantiles(point: np.ndarray, residual_quantiles: np.ndarray | None) -> np.ndarray:
    """point (H,), residual_quantiles (H, Q) of (y - point) from train years -> (H, Q)."""
    if residual_quantiles is None:
        return np.repeat(point[:, None], 21, axis=1)
    return point[:, None] + residual_quantiles
