"""Climatology baseline: hour-of-day x day-of-year quantiles from the train years (2005-2021).

Day-of-year uses a +-7 day window to get enough samples per (hour, doy) cell.
"""

import numpy as np
import pandas as pd

from eval.forecasts import QUANTILES


def fit(series: pd.Series, years=(2005, 2021), window: int = 7) -> np.ndarray:
    """series: hourly values with a UTC DatetimeIndex. Returns table (24, 366, Q)."""
    s = series[(series.index.year >= years[0]) & (series.index.year <= years[1])].dropna()
    hod, doy = s.index.hour.to_numpy(), s.index.day_of_year.to_numpy() - 1
    v = s.to_numpy()
    table = np.full((24, 366, len(QUANTILES)), np.nan)
    for h in range(24):
        vh, dh = v[hod == h], doy[hod == h]
        for d in range(366):
            dist = np.abs(dh - d)
            sel = np.minimum(dist, 366 - dist) <= window
            if sel.any():
                table[h, d] = np.quantile(vh[sel], QUANTILES)
    return table


def predict(table: np.ndarray, times: pd.DatetimeIndex) -> np.ndarray:
    return table[times.hour.to_numpy(), times.day_of_year.to_numpy() - 1]
