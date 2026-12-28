"""Per-lead summary from the forecast table: CRPS, MAE, Hit@1, 80% coverage, skill vs references,
and (with --vs) paired significance against a reference model.

    uv run python -m eval.report $TSFM_RUNS/forecasts/*__T1__2024-2025.parquet
    uv run python -m eval.report --stride-days 4 --vs lightgbm $TSFM_RUNS/forecasts/*__T[1-3]__2024-2025.parquet

Each file is reduced to per-row scores before combining, so memory stays ~100 B/row regardless of model count
(the full quantile tables for 7 models x 2.2M rows OOM'd a 15 GB laptop).

Rows are compared per task on the rows every model of that task has (same sample for all). Use --stride-days
to put every task on one origin grid (the GPU big-TSFM runs are thinned); never compare tasks on different grids.
"""

import argparse
import math

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from eval.forecasts import QCOLS, QUANTILES
from eval.metrics import crps_quantile
from eval.pairwise import block_bootstrap_ci, diebold_mariano

BUCKETS = [(1, 6), (7, 24), (25, 48)]
KEY = ["task", "station", "origin", "lead"]
LABELS = [f"{lo}-{hi}h" for lo, hi in BUCKETS]


def per_row(df: pd.DataFrame) -> pd.DataFrame:
    """Forecast table -> slim per-row scores (model, key, crps, ae, in80, w80); drops rows with NaN y/quantiles."""
    df = df[df["y"].notna() & df[QCOLS].notna().all(axis=1)]
    q, y = df[QCOLS].to_numpy(np.float64), df["y"].to_numpy(np.float64)
    lv = list(np.round(QUANTILES, 2))
    lo, hi, med = q[:, lv.index(0.1)], q[:, lv.index(0.9)], q[:, lv.index(0.5)]
    out = df[["model"] + KEY].copy()
    out["model"] = out["model"].astype(str)
    out["task"] = out["task"].astype(str)
    out["crps"] = crps_quantile(q, y).astype(np.float32)
    out["ae"] = np.abs(med - y).astype(np.float32)
    out["in80"] = (y >= lo) & (y <= hi)
    out["w80"] = (hi - lo).astype(np.float32)
    return out


def on_grid(df: pd.DataFrame, stride_days: int, first_year: int | None = None) -> pd.DataFrame:
    """Keep origins on the data_knmi.tasks.origins grid for stride_days (day 0 = Jan 1 of the first year).
    Pass first_year when df is only part of a file (e.g. one parquet batch), which may not contain it."""
    if stride_days <= 1:
        return df
    o = pd.to_datetime(df["origin"])
    day0 = pd.Timestamp(f"{first_year or o.dt.year.min()}-01-01", tz=o.dt.tz)
    return df[((o.dt.normalize() - day0).dt.days % stride_days == 0).to_numpy()]


def common_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Per task: rows that every model of that task has."""
    keep = []
    for _, g in df.groupby("task", sort=False):
        n = g["model"].nunique()
        c = g.groupby(KEY, observed=True)["model"].transform("size") == n
        dropped = 1 - c.mean()
        if dropped > 0.001:
            print(f"note: task {g['task'].iloc[0]}: {100 * dropped:.2f}% of rows lack some model; scoring common rows")
        keep.append(g[c.to_numpy()])
    return pd.concat(keep, ignore_index=True)


def bucket(lead: pd.Series) -> pd.Series:
    return pd.cut(lead, [lo - 1 for lo, _ in BUCKETS] + [BUCKETS[-1][1]], labels=LABELS).astype(str)


def lead_table(df: pd.DataFrame, scored: bool = False) -> pd.DataFrame:
    """CRPS etc. by task x model x lead bucket, on common rows per task."""
    if not scored:
        df = per_row(df)
    df = common_rows(df)
    df = df.assign(bucket=bucket(df["lead"]), hit1=df["ae"] <= 1)
    t = (df.groupby(["task", "model", "bucket"], observed=True)
           .agg(crps=("crps", "mean"), mae=("ae", "mean"), **{"hit@1": ("hit1", "mean")},
                cov80=("in80", "mean"), width80=("w80", "mean"))
           .reset_index().rename(columns={"bucket": "lead"}))
    for ref in ("seasonal_naive", "climatology"):
        r = t[t.model == ref].set_index(["task", "lead"])["crps"]
        if len(r):
            t[f"skill_vs_{ref}_%"] = 100 * (1 - t["crps"] / pd.Series(list(zip(t.task, t.lead))).map(r).to_numpy())
    if "task" in t and t["task"].nunique() == 1:
        t = t.drop(columns="task")
    return t


def paired(df: pd.DataFrame, ref: str) -> pd.DataFrame:
    """Each model vs ref, per task and lead bucket, on common rows: CRPS difference in % of ref with a 95%
    moving-block bootstrap CI (7-day blocks) and a Diebold-Mariano p-value. Stations share the weather, so the
    unit is the origin (CRPS averaged over stations and leads); the HAC lag covers the forecast overlap."""
    df = common_rows(df)
    df = df.assign(bucket=bucket(df["lead"]))
    rows = []
    for (task, b), g in df.groupby(["task", "bucket"], sort=False):
        per_origin = g.groupby(["model", "origin"])["crps"].mean().unstack("model").sort_index()
        if ref not in per_origin:
            continue
        spacing_h = np.median(np.diff(per_origin.index.values).astype("timedelta64[h]").astype(float))
        hi_lead = BUCKETS[LABELS.index(b)][1]
        h = max(1, math.ceil(hi_lead / spacing_h))  # forecasts overlap for h-1 origins
        block = max(1, round(7 * 24 / spacing_h))
        r = per_origin[ref]
        for m in per_origin.columns.drop(ref):
            d = per_origin[m] - r
            mean, lo, hi = block_bootstrap_ci(d.to_numpy(), block=block)
            _, p = diebold_mariano(per_origin[m].to_numpy(), r.to_numpy(), h=h)
            rows.append({"task": task, "lead": b, "model": m, f"vs_{ref}_%": 100 * mean / r.mean(),
                         "ci_lo_%": 100 * lo / r.mean(), "ci_hi_%": 100 * hi / r.mean(), "dm_p": p,
                         "n_origins": len(d), "verdict": "better" if hi < 0 else "worse" if lo > 0 else "tie"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("forecasts", nargs="+", help="parquet files (one per model or group of models)")
    ap.add_argument("--stride-days", type=int, default=1, help="score only origins on this grid (see on_grid)")
    ap.add_argument("--vs", default=None, help="reference model for paired CIs / DM tests")
    a = ap.parse_args()
    parts = []
    for f in a.forecasts:
        # grid anchored on the file's first year: a single batch may hold only the second year
        y0 = int(pd.to_datetime(pq.read_table(f, columns=["origin"])["origin"].to_pandas()).dt.year.min())
        parts += [per_row(on_grid(b.to_pandas(), a.stride_days, y0))
                  for b in pq.ParquetFile(f).iter_batches(batch_size=500_000)]
    df = pd.concat(parts, ignore_index=True)
    with pd.option_context("display.width", 220, "display.precision", 3, "display.max_rows", 500):
        print(lead_table(df, scored=True).to_string(index=False))
        if a.vs:
            print()
            print(paired(df, a.vs).to_string(index=False))


if __name__ == "__main__":
    main()
