"""Known-future covariates computed from time and position: calendar sin/cos, solar elevation,
clear-sky global radiation. NOAA-style approximations; plenty for covariates."""

import numpy as np
import pandas as pd


def solar_elevation(times: pd.DatetimeIndex, lat: float, lon: float) -> np.ndarray:
    """Solar elevation in degrees at UTC times (use the interval midpoint for hour-ending sums)."""
    doy = times.day_of_year.to_numpy()
    hour = times.hour.to_numpy() + times.minute.to_numpy() / 60
    g = 2 * np.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
            + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    tst = hour * 60 + eqt + 4 * lon  # true solar time, minutes
    ha = np.radians(tst / 4 - 180)
    la = np.radians(lat)
    cosz = np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha)
    return np.degrees(np.arcsin(np.clip(cosz, -1, 1)))


def clear_sky_ghi(elev_deg: np.ndarray) -> np.ndarray:
    """Haurwitz clear-sky global horizontal irradiance, W/m^2."""
    cz = np.sin(np.radians(elev_deg))
    return np.where(cz > 0, 1098 * cz * np.exp(-0.057 / np.maximum(cz, 1e-3)), 0.0)


def known_future_features(times: pd.DatetimeIndex, lat: float, lon: float) -> pd.DataFrame:
    """Covariates for T2+: hour-of-day and day-of-year sin/cos, solar elevation, clear-sky radiation.
    Times are interval ends (hour-ending); solar terms use the interval midpoint."""
    mid = times - pd.Timedelta(minutes=30)
    hod = 2 * np.pi * times.hour.to_numpy() / 24
    doy = 2 * np.pi * (times.day_of_year.to_numpy() - 1) / 365.25
    elev = solar_elevation(mid, lat, lon)
    return pd.DataFrame({"hod_sin": np.sin(hod), "hod_cos": np.cos(hod), "doy_sin": np.sin(doy), "doy_cos": np.cos(doy),
                         "sun_elev": elev, "clear_sky": clear_sky_ghi(elev)}, index=times)
