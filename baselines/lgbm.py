"""LightGBM baseline: one global model across stations, direct multi-horizon with the lead
as a feature, trained on 2005-2021, early stopping + a small grid on 2022-2023, tested on 2024-2025.

Target: T(origin + lead) - T_last, with T_last the last observed temperature at the origin.
Quantiles: point forecast + per-lead quantiles of the 2022-2023 residuals (split-conformal style; one model
instead of 21 quantile models).

Features (each task adds to the previous one, mirroring what our model gets):
  T1: temperature lags, rolling stats, seasonal-naive values for the target hour, station lat/lon/alt
  T2: + calendar/solar covariates at the target time and at the origin
  T3: + same-station past weather at the origin (TD, P, u, v, N, Q, U) and pressure/temperature tendencies
  T4: + the fixed distance-nearest neighbours' temperature and pressure (levels and 3 h tendencies)

    uv run --extra lgbm python -m baselines.lgbm --task T1
"""

import argparse
import itertools
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from data_knmi.load import KNMI
from data_knmi.tasks import LOCAL_VARS, TEST_YEARS, VAL_YEARS, origins
from eval.forecasts import QUANTILES, to_frame_batch
from train.config import runs_dir

TRAIN_YEARS = (2005, 2021)
HORIZON = 48
T_LAGS = [0, 1, 2, 3, 6, 12, 18, 24, 36, 48, 72, 168]


class StationCache:
    """Per-station arrays used by the features: forward-filled T, rolling stats."""

    def __init__(self, d: KNMI):
        self.d = d
        self.cache = {}

    def __getitem__(self, s):
        if s not in self.cache:
            T = pd.Series(self.d.values[s]["T"])
            self.cache[s] = {
                "T": T.to_numpy(np.float32),
                "Tf": T.ffill().to_numpy(np.float32),
                "mean24": T.rolling(24, min_periods=12).mean().to_numpy(np.float32),
                "std24": T.rolling(24, min_periods=12).std().to_numpy(np.float32),
                "min24": T.rolling(24, min_periods=12).min().to_numpy(np.float32),
                "max24": T.rolling(24, min_periods=12).max().to_numpy(np.float32),
                "mean168": T.rolling(168, min_periods=84).mean().to_numpy(np.float32),
            }
        return self.cache[s]


def features(task: str, s: int, p: np.ndarray, h: np.ndarray, d: KNMI, sc: StationCache) -> tuple[pd.DataFrame, np.ndarray]:
    """Rows (origin position p, lead h) for station s -> features, base (= T_last)."""
    c = sc[s]
    T, base = c["T"], c["Tf"][p]
    f = {"lead": h.astype(np.float32)}
    for k in T_LAGS:
        f[f"T_lag{k}"] = T[p - k] - base
    for k in ("mean24", "std24", "min24", "max24", "mean168"):
        f[k] = c[k][p] - (0 if k == "std24" else base)
    back = 24 * np.ceil(h / 24).astype(int)
    f["snaive"] = T[p + h - back] - base  # same hour, most recent observed day
    f["snaive2"] = T[p + h - back - 24] - base
    for k in ("lat", "lon", "alt"):
        f[k] = np.full(len(p), d.meta.loc[s, k], np.float32)
    if task != "T1":
        for name, v in zip(d.future_names, d.future[s]):
            f[f"{name}@target"] = v[p + h]
            f[f"{name}@origin"] = v[p]
    if task in ("T3", "T4"):
        vals = d.values[s]
        for k in LOCAL_VARS:
            if k in vals:
                f[k] = vals[k][p]
        f["dP3"] = vals["P"][p] - vals["P"][p - 3]
        f["dP24"] = vals["P"][p] - vals["P"][p - 24]
        f["spread"] = vals["T"][p] - vals["TD"][p]
        f["Q_sum24"] = pd.Series(vals["Q"]).rolling(24, min_periods=12).sum().to_numpy(np.float32)[p]
    if task == "T4":
        for i, n in enumerate(d.nbrs[s]):
            vn = d.values[n]
            f[f"n{i}_dT"] = vn["T"][p] - base
            f[f"n{i}_dT3"] = vn["T"][p] - vn["T"][p - 3]
            f[f"n{i}_dP"] = vn["P"][p] - d.values[s]["P"][p]
            f[f"n{i}_dP3"] = vn["P"][p] - vn["P"][p - 3]
    return pd.DataFrame(f), base


def build_set(task, d, sc, years, leads_per_origin=None, seed=0):
    """All stations, 00/12 UTC origins in `years`. leads_per_origin=None -> all 48 leads."""
    rng = np.random.default_rng(seed)
    pos = np.array([d.pos(o) for o in origins(d.index, years)])
    pos = pos[(pos >= 200) & (pos + HORIZON < len(d.index))]
    Xs, ys, meta = [], [], []
    for s in d.stations:
        if leads_per_origin is None:
            p = np.repeat(pos, HORIZON)
            h = np.tile(np.arange(1, HORIZON + 1), len(pos))
        else:
            p = np.repeat(pos, leads_per_origin)
            h = np.concatenate([rng.choice(np.arange(1, HORIZON + 1), leads_per_origin, replace=False) for _ in pos])
        X, base = features(task, s, p, h, d, sc)
        Xs.append(X)
        ys.append(sc[s]["T"][p + h] - base)
        meta.append(pd.DataFrame({"station": s, "p": p, "h": h, "base": base}))
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), pd.concat(meta, ignore_index=True)


def fit(Xtr, ytr, Xva, yva, params, threads):
    ok_tr, ok_va = np.isfinite(ytr), np.isfinite(yva)
    dtr = lgb.Dataset(Xtr[ok_tr], ytr[ok_tr], free_raw_data=True)
    dva = lgb.Dataset(Xva[ok_va], yva[ok_va], reference=dtr)
    p = {"objective": "l1", "learning_rate": 0.05, "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
         "num_threads": threads, "verbose": -1, "seed": 0, **params}
    return lgb.train(p, dtr, num_boost_round=3000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(200)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="T1")
    ap.add_argument("--leads-per-origin", type=int, default=12, help="random leads per training origin (memory)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--stations", type=int, nargs="*", default=None, help="subset (debugging)")
    a = ap.parse_args()
    t0 = time.time()
    d = KNMI()
    if a.stations:  # keep the neighbour lists of the full network
        d.meta = d.meta.loc[a.stations]
    sc = StationCache(d)
    out = runs_dir() / "forecasts"
    out.mkdir(parents=True, exist_ok=True)

    Xtr, ytr, _ = build_set(a.task, d, sc, TRAIN_YEARS, a.leads_per_origin, seed=0)
    Xes, yes, _ = build_set(a.task, d, sc, VAL_YEARS, a.leads_per_origin, seed=1)  # early stopping / grid
    print(f"{a.task}: train {Xtr.shape}, val {Xes.shape}, {Xtr.shape[1]} features ({time.time() - t0:.0f}s)", flush=True)

    best = None
    for leaves, min_leaf in itertools.product([63, 255], [1000]):  # 1000 won the 2-station dry run; more data only favours it
        params = {"num_leaves": leaves, "min_data_in_leaf": min_leaf}
        m = fit(Xtr, ytr, Xes, yes, params, a.threads)
        score = m.best_score["valid_0"]["l1"]
        print(f"  {params}: val MAE {score:.4f} at {m.best_iteration} rounds ({time.time() - t0:.0f}s)", flush=True)
        if best is None or score < best[0]:
            best = (score, params, m)
    _, params, model = best
    del Xtr, ytr

    # conformal residual quantiles per lead from the full validation set (all 48 leads)
    Xva, yva, mva = build_set(a.task, d, sc, VAL_YEARS)
    res = yva - model.predict(Xva, num_iteration=model.best_iteration)
    resq = np.stack([np.nanquantile(res[mva.h.to_numpy() == h], QUANTILES) for h in range(1, HORIZON + 1)])

    for years in (VAL_YEARS, TEST_YEARS):
        X, y, m = (Xva, yva, mva) if years == VAL_YEARS else build_set(a.task, d, sc, years)
        pred = model.predict(X, num_iteration=model.best_iteration) + m.base.to_numpy()
        q = pred[:, None] + resq[m.h.to_numpy() - 1]
        n = len(m) // HORIZON  # rows are (station, origin) blocks of 48 consecutive leads
        stations = m.station.to_numpy()[::HORIZON]
        orgs = d.index[m.p.to_numpy()[::HORIZON]]
        df = to_frame_batch("lightgbm", a.task, stations, orgs, q.reshape(n, HORIZON, -1),
                            (y + m.base.to_numpy()).reshape(n, HORIZON))
        f = out / f"lightgbm__{a.task}__{years[0]}-{years[1]}.parquet"
        df.to_parquet(f, index=False)
        print(f"  -> {f} ({len(df)} rows)", flush=True)
    info = {"task": a.task, "params": params, "best_iteration": model.best_iteration, "val_mae_change": best[0],
            "n_features": model.num_feature(), "minutes": (time.time() - t0) / 60,
            "top_features": sorted(zip(model.feature_name(), model.feature_importance("gain").round().tolist()),
                                   key=lambda t: -t[1])[:15]}
    (out / f"lightgbm__{a.task}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
