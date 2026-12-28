"""Load cleaned KNMI stations onto one shared hourly UTC index, select complete stations."""

import numpy as np
import pandas as pd

from data_knmi.solar import known_future_features
from data_knmi.stations import neighbours, parse_station_header
from train.config import data_dir

START, END = "2005-01-01 01:00", "2026-01-03 00:00"  # 2 days past the data: room for 48 h leads from the last origin


class KNMI:
    """values[stn][var] -> float32 array on `index`; future[stn] -> (n_features, T) known-future covariates."""

    def __init__(self, stations: list[int] | None = None, min_complete: float = 0.9, years=(2005, 2025), k_nbrs: int = 6):
        root = data_dir() / "knmi"
        meta = parse_station_header((root / "raw" / "stations_header.txt").read_text())
        self.index = pd.date_range(START, END, freq="h", tz="UTC", name="time")
        frames = {}
        for f in sorted((root / "clean").glob("*.parquet")):
            s = int(f.stem)
            if stations is None or s in stations:
                frames[s] = pd.read_parquet(f).reindex(self.index)
        sel = (self.index.year >= years[0]) & (self.index.year <= years[1])
        self.completeness = {s: float(df["T"][sel].notna().mean()) if "T" in df else 0.0 for s, df in frames.items()}
        keep = [s for s, c in self.completeness.items() if c >= min_complete and s in meta.index]
        self.meta = meta.loc[keep]
        self.values = {s: {c: frames[s][c].to_numpy(np.float32) for c in frames[s].columns} for s in keep}
        self.nbrs = neighbours(self.meta, k=min(k_nbrs, len(keep) - 1)) if len(keep) > 1 else {s: [] for s in keep}
        self.future = {}
        for s in keep:
            kf = known_future_features(self.index, self.meta.loc[s, "lat"], self.meta.loc[s, "lon"])
            self.future[s] = kf.to_numpy(np.float32).T
        self.future_names = list(kf.columns) if keep else []

    @property
    def stations(self) -> list[int]:
        return list(self.meta.index)

    def pos(self, t: pd.Timestamp) -> int:
        return int(self.index.get_loc(t))
