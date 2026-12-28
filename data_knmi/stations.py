"""Station metadata, completeness filter and fixed distance-based neighbour sets (T4)."""


import numpy as np
import pandas as pd


def parse_station_header(text: str) -> pd.DataFrame:
    """Parse the '# STN LON(east) LAT(north) ALT(m) NAME' block of a KNMI response."""
    rows, on = [], False
    for line in text.splitlines():
        if line.startswith("# STN") and "LON" in line:
            on = True
            continue
        if on:
            parts = line.lstrip("#").split()
            if not parts or not parts[0].isdigit():
                break
            rows.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), " ".join(parts[4:])))
    return pd.DataFrame(rows, columns=["stn", "lon", "lat", "alt", "name"]).set_index("stn")


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def neighbours(stations: pd.DataFrame, k: int = 6) -> dict[int, list[int]]:
    """k nearest stations by great-circle distance. Fixed per station; no wind-based selection."""
    lat, lon = stations["lat"].to_numpy(), stations["lon"].to_numpy()
    d = haversine_km(lat[:, None], lon[:, None], lat[None], lon[None])
    np.fill_diagonal(d, np.inf)
    ids = stations.index.to_numpy()
    return {int(ids[i]): [int(ids[j]) for j in np.argsort(d[i])[:k]] for i in range(len(ids))}


def completeness(df: pd.DataFrame, var: str = "T") -> float:
    """Fraction of non-missing hourly values of var over the frame's full hourly range."""
    return float(df[var].notna().mean()) if len(df) else 0.0
