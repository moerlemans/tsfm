"""Which model is really better: win rate, block-bootstrap CIs, Diebold-Mariano."""

import math

import numpy as np


def win_rate(abs_err_a: np.ndarray, abs_err_b: np.ndarray) -> float:
    """P(|e_A| < |e_B|), ties count half."""
    return float((abs_err_a < abs_err_b).mean() + 0.5 * (abs_err_a == abs_err_b).mean())


def block_bootstrap_ci(d_daily: np.ndarray, block: int = 7, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """Moving-block bootstrap CI for the mean of a daily series (e.g. daily mean loss difference A - B)."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d_daily, dtype=float)
    n = len(d)
    nb = math.ceil(n / block)
    starts = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (starts[..., None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    means = d[idx].mean(-1)
    return float(d.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def newey_west_lrv(d: np.ndarray, lag: int) -> float:
    """Long-run variance with Bartlett weights."""
    d = d - d.mean()
    T = len(d)
    v = d @ d / T
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / T
    return float(v)


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int):
    """DM test with Newey-West HAC (lag h-1) and the Harvey-Leybourne-Newbold correction. h is in units of the
    loss series step (origins), not hours: with 12-hourly origins and 48 h leads, h = 4.

    loss_a/loss_b: per-origin losses (already averaged across stations, since stations share weather),
    in time order. Returns (statistic, two-sided p-value) using a t(T-1) reference. Negative = A better.
    """
    from scipy import stats  # optional dependency, only needed here

    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    T = len(d)
    lrv = max(newey_west_lrv(d, max(h - 1, 0)), 1e-12)
    dm = d.mean() / math.sqrt(lrv / T)
    hln = math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=T - 1)
    return float(stat), float(p)
