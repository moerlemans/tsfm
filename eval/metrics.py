"""Interpretable headline metrics. All take arrays; group by lead/model with pandas outside.

e = median - y (degC).
"""

import numpy as np

from eval.forecasts import QUANTILES


def crps_quantile(q: np.ndarray, y: np.ndarray, levels=QUANTILES) -> np.ndarray:
    """CRPS approximated by 2 * mean pinball loss over the quantile levels. q (n, Q), y (n,) -> (n,)."""
    lv = np.asarray(levels)
    d = y[:, None] - q
    return 2 * np.maximum(lv * d, (lv - 1) * d).mean(-1)


def summary(q: np.ndarray, y: np.ndarray, levels=QUANTILES) -> dict:
    lv = list(np.round(levels, 2))
    med = q[:, lv.index(0.5)]
    ae = np.abs(med - y)
    lo80, hi80 = q[:, lv.index(0.1)], q[:, lv.index(0.9)]
    lo98, hi98 = q[:, lv.index(0.01)], q[:, lv.index(0.99)]
    return {
        "n": len(y),
        "mae": ae.mean(),
        "hit@0.5": (ae <= 0.5).mean(),
        "hit@1": (ae <= 1).mean(),
        "hit@2": (ae <= 2).mean(),
        "p50_abs_err": np.percentile(ae, 50),
        "p90_abs_err": np.percentile(ae, 90),
        "p99_abs_err": np.percentile(ae, 99),
        "big_miss>3": (ae > 3).mean(),
        "cov80": ((y >= lo80) & (y <= hi80)).mean(),
        "width80": (hi80 - lo80).mean(),
        "cov98": ((y >= lo98) & (y <= hi98)).mean(),
        "width98": (hi98 - lo98).mean(),
        "crps": crps_quantile(q, y, levels).mean(),
    }


def skill(crps_model: float, crps_ref: float) -> float:
    """1 - CRPS_model / CRPS_ref, in %."""
    return 100 * (1 - crps_model / crps_ref)


def useful_horizon(leads: np.ndarray, skill_vs_clim: np.ndarray) -> int:
    """Largest lead with positive skill vs. climatology (0 if none)."""
    ok = leads[skill_vs_clim > 0]
    return int(ok.max()) if len(ok) else 0
