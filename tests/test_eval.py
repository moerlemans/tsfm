import numpy as np

from eval.forecasts import QUANTILES
from eval.metrics import crps_quantile, summary
from eval.pairwise import block_bootstrap_ci, diebold_mariano, win_rate


def test_crps_point_forecast_is_twice_mean_abs_error_times_mean_level_weight():
    q = np.zeros((1, len(QUANTILES)))
    y = np.array([1.0])
    # degenerate forecast at 0: CRPS approx = 2 * mean(levels) * 1 = 1
    assert np.isclose(crps_quantile(q, y), 2 * np.mean(QUANTILES))


def test_summary_calibrated_gaussian():
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    y = rng.normal(size=50000)
    q = np.tile(norm.ppf(QUANTILES), (len(y), 1))
    s = summary(q, y)
    assert abs(s["cov80"] - 0.8) < 0.01 and abs(s["cov98"] - 0.98) < 0.005


def test_pairwise():
    rng = np.random.default_rng(0)
    a, b = np.abs(rng.normal(size=1000)), np.abs(rng.normal(size=1000)) + 0.2
    assert win_rate(a, b) > 0.5
    m, lo, hi = block_bootstrap_ci(a - b)
    assert lo < m < hi < 0
    stat, p = diebold_mariano(a, b, h=6)
    assert stat < 0 and p < 0.01
    _, p_same = diebold_mariano(a, a + rng.normal(scale=1e-3, size=1000), h=6)
    assert p_same > 0.01


def test_map_quantiles_interpolates_and_extrapolates():
    from scipy.stats import norm

    from baselines.tsfm_runners.common import map_quantiles
    lv9 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    q9 = norm.ppf(lv9)[None]
    q21 = map_quantiles(q9, lv9)[0]
    assert np.allclose(q21, norm.ppf(QUANTILES), atol=0.03)  # normal tails recovered from a normal
    q21b = map_quantiles(norm.ppf(QUANTILES)[None], QUANTILES)[0]
    assert np.allclose(q21b, norm.ppf(QUANTILES), atol=1e-6)  # identity on our own levels


def test_seasonal_naive_skips_missing_days():
    from baselines.naive import seasonal_naive
    ctx = np.arange(100.0)
    ctx[-24] = np.nan  # yesterday, same hour as lead 1
    f = seasonal_naive(ctx, 3)
    assert f[0] == ctx[-48] and f[1] == ctx[-23] and np.isfinite(f).all()
