"""Numbers for the blog, in understandable units (degrees C), on the test years 2024-25.

    PYTHONPATH=. python -m plots.blog_numbers

Writes results/blog/*.csv:
  t4_table.csv       T4 (every 8th day): every model + persistence/seasonal naive/climatology. Per lead bucket:
                     MAE, 90th/95th-percentile absolute error, worst miss, CRPS (weighted quantile score), 80% coverage
  t1_table.csv       the same for T1 (every origin; for the "our model" section)
  ours_by_task.csv   MAE/CRPS per task T1-T4 x lead bucket on one grid (every 8th day) for ours, Timestral-5M and
                     the best big TSFM (Timestral-209M) + LightGBM
  context.csv        context-window benchmark (T4, every 8th day): MAE/CRPS per model family x context x lead bucket
Rows are compared on the forecasts every model in a table has (common rows).
"""

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from eval.report import BUCKETS, common_rows, on_grid, per_row
from train.config import runs_dir

F = runs_dir() / "forecasts"
OUT = Path("results/blog")


def load(files, task=None, stride=1):
    parts = []
    for f in files:
        d = per_row(pd.read_parquet(f))
        if task:
            d["task"] = task  # the T1 references (persistence etc.) are the same forecasts on every task
        parts.append(on_grid(d, stride) if stride > 1 else d)
    return common_rows(pd.concat(parts, ignore_index=True))


def bucket(lead):
    out = pd.Series(index=lead.index, dtype=object)
    for lo, hi in BUCKETS:
        out[(lead >= lo) & (lead <= hi)] = f"{lo}-{hi} h"
    return out


def summarise(df, by):
    df = df.assign(bucket=bucket(df["lead"]))
    g = df.groupby(by + ["bucket"], observed=True)
    return g.agg(mae=("ae", "mean"), p90=("ae", lambda a: np.quantile(a, 0.9)), p95=("ae", lambda a: np.quantile(a, 0.95)),
                 worst=("ae", "max"), crps=("crps", "mean"), cov80=("in80", "mean"), n=("ae", "size")).reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    refs = F / "references__T1__2024-2025.parquet"
    models = lambda t: [f for f in glob.glob(str(F / f"*__{t}__2024-2025.parquet")) if "sym" not in f and "references" not in f]

    t4 = load(models("T4") + [refs], task="T4", stride=8)
    summarise(t4, ["model"]).to_csv(OUT / "t4_table.csv", index=False)
    t1 = load(models("T1") + [refs])
    summarise(t1, ["model"]).to_csv(OUT / "t1_table.csv", index=False)

    keep = ["ours-5M", "timestral-5M", "timestral-209M", "lightgbm"]
    rows = []
    for t in ("T1", "T2", "T3", "T4"):
        d = load([f for f in models(t) if any(f"/{k}__" in f for k in keep)], stride=8)
        rows.append(d)
    by_task = pd.concat(rows, ignore_index=True)
    # one grid for all tasks: keep the forecasts present in every task
    k = ["station", "origin", "lead"]
    n_tasks = by_task.groupby(k + ["model"], observed=True)["task"].transform("nunique")
    by_task = by_task[n_tasks == 4]
    summarise(by_task, ["task", "model"]).to_csv(OUT / "ours_by_task.csv", index=False)

    ctx = [f for f in sorted(glob.glob(str(F / "context" / "*.parquet"))) if "lgbm-window" not in f]
    for C in (168, 512, 1024, 2048, 8192):  # per-window LightGBM only once a context is complete (runs in chunks)
        parts = glob.glob(str(F / "context" / f"lgbm-window@C{C}__part*.parquet"))
        if parts and sum(len(pd.read_parquet(p, columns=["lead"])) for p in parts) == 32 * 184 * 48:
            ctx += parts
    if ctx:
        c = load(ctx + [str(F / "lightgbm__T4__2024-2025.parquet")], stride=8)
        s = summarise(c, ["model"])
        s["family"] = s.model.str.split("@").str[0]
        s["context_h"] = s.model.str.extract(r"@C(\d+)")[0].astype(float)
        s.to_csv(OUT / "context.csv", index=False)
    print("->", OUT)


if __name__ == "__main__":
    main()
