"""Clean raw KNMI hourly CSVs into one parquet per station (UTC index, SI-ish units, NaN gaps).

Conventions (from the KNMI header):
  - HH = 1..24, hour-ending in UT: HH=5 covers 04:00-05:00 UT. Instantaneous variables (T, TD, P, U, N,
    FF, DD) are observed at the end of the hour; sums/means (Q, SQ, RH, DR, FH) cover the hour ending at HH.
    We timestamp every row at date + HH hours (UTC), i.e. the end of the interval.
  - 0.1-unit variables are divided by 10. RH/SQ use -1 for "< 0.05" -> 0.025.
  - N = 9 means sky invisible -> NaN. DD = 990 (variable) -> NaN direction; DD = 0 means calm.
  - Wind is converted to u/v from FH (hourly mean speed) and DD (direction wind comes FROM).

    uv run python -m data_knmi.clean
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd

from train.config import data_dir

TENTHS = ["FH", "FF", "T", "TD", "SQ", "DR", "RH", "P"]


def read_raw(path: Path) -> pd.DataFrame:
    lines = [l for l in path.read_text().splitlines() if l and not l.startswith("#")]
    header = [l for l in path.read_text().splitlines() if l.startswith("# STN,")]
    if not lines or not header:
        return pd.DataFrame()
    cols = [c.strip() for c in header[0].lstrip("#").split(",")]
    df = pd.read_csv(io.StringIO("\n".join(lines)), header=None, names=cols, skipinitialspace=True, na_values=[""])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    ts = pd.to_datetime(df["YYYYMMDD"].astype(str), format="%Y%m%d", utc=True) + pd.to_timedelta(df["HH"], unit="h")
    out = pd.DataFrame(index=pd.DatetimeIndex(ts, name="time"))
    for c in df.columns:
        if c in ("STN", "YYYYMMDD", "HH"):
            continue
        v = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        if c in ("RH", "SQ"):
            v = np.where(v == -1, 0.25, v)  # "< 0.05" -> 0.025 after /10
        if c in TENTHS:
            v = v / 10.0
        if c == "N":
            v = np.where(v == 9, np.nan, v)
        if c == "DD":
            v = np.where(v == 990, np.nan, v)
        out[c] = v
    if {"FH", "DD"} <= set(out.columns):
        # meteorological direction: wind FROM DD degrees -> u (eastward), v (northward)
        rad = np.radians(out["DD"])
        calm = out["DD"] == 0
        out["u"] = np.where(calm, 0.0, -out["FH"] * np.sin(rad))
        out["v"] = np.where(calm, 0.0, -out["FH"] * np.cos(rad))
    full = pd.date_range(out.index.min(), out.index.max(), freq="h", tz="UTC", name="time")
    return out[~out.index.duplicated()].reindex(full)


def main():
    raw = data_dir() / "knmi" / "raw"
    dst = data_dir() / "knmi" / "clean"
    dst.mkdir(parents=True, exist_ok=True)
    stns = sorted({p.name.split("_")[0] for p in raw.glob("*_*.csv")})
    for s in stns:
        parts = [clean(read_raw(p)) for p in sorted(raw.glob(f"{s}_*.csv"))]
        parts = [p for p in parts if len(p)]
        if not parts:
            continue
        df = pd.concat(parts).sort_index()
        df = df[~df.index.duplicated()]
        df.to_parquet(dst / f"{s}.parquet")
        print(s, len(df), f"T completeness {df['T'].notna().mean():.3f}")


if __name__ == "__main__":
    main()
