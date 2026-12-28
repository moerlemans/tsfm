"""End-to-end KNMI eval pipeline on fake station data: loader, task builders (no leakage), runners, report."""

import numpy as np
import pandas as pd
import pytest
import torch

from tests.conftest import QS

HEADER = """# STN         LON(east)   LAT(north)  ALT(m)      NAME
# 260         5.180       52.100      1.90        De Bilt
# 280         6.585       53.125      5.20        Groningen
# 344         4.447       51.962      -4.30       Rotterdam
# 999         4.000       52.000      0.00        Sparse
"""


@pytest.fixture(scope="module")
def knmi(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    (root / "knmi" / "raw").mkdir(parents=True)
    (root / "knmi" / "clean").mkdir()
    (root / "knmi" / "raw" / "stations_header.txt").write_text(HEADER)
    idx = pd.date_range("2005-01-01 01:00", "2026-01-01 00:00", freq="h", tz="UTC", name="time")
    rng = np.random.default_rng(0)
    h = np.arange(len(idx))
    for s in (260, 280, 344, 999):
        T = 10 + 8 * np.sin(2 * np.pi * h / 8766) + 4 * np.sin(2 * np.pi * h / 24) + rng.normal(size=len(idx))
        if s == 999:
            T[rng.random(len(idx)) < 0.5] = np.nan  # fails the 90% completeness filter
        df = pd.DataFrame({"T": T, "TD": T - 3, "P": 1013 + rng.normal(size=len(idx)), "u": 0.0, "v": 1.0,
                           "N": 4.0, "Q": 10.0, "U": 80.0}, index=idx)
        df.to_parquet(root / "knmi" / "clean" / f"{s}.parquet")
    import os
    os.environ["TSFM_DATA"] = str(root)
    from data_knmi.load import KNMI
    return KNMI(k_nbrs=2)


def test_loader_selects_complete_stations(knmi):
    assert knmi.stations == [260, 280, 344]
    assert knmi.nbrs[260] == [344, 280]


def test_tasks_have_no_leakage(knmi):
    from data_knmi.tasks import build, origins
    from model.roles import FUTURE, TARGET
    o = origins(knmi.index, (2022, 2023))[5]
    for task, n_tgt in [("T1", 1), ("T2", 1), ("T3", 1), ("T4", 3)]:
        x, roles, names, y = build(task, 260, o, knmi, context=256, horizon=48)
        assert x.shape[1] == 256 + 48 and (roles == TARGET).sum() == n_tgt == len(y)
        assert np.isnan(x[roles != FUTURE, 256:]).all()
        assert np.isfinite(x[roles == FUTURE]).all()
        p = knmi.pos(o)
        assert np.array_equal(y[0], knmi.values[260]["T"][p + 1 : p + 49])  # lead 1 = origin + 1 h
        assert x[0, 255] == knmi.values[260]["T"][p]


def test_runners_and_report(knmi, tmp_path):
    from data_knmi.tasks import origins
    from eval.report import lead_table
    from eval.run_knmi import run_climatology, run_naive, run_ours
    from model.tsfm import TSFM

    orgs = origins(knmi.index, (2022, 2022), stride_days=30)
    cfg = dict(patch=8, d_model=32, n_blocks=4, head_dim=16, variate_every=2, horizon_patches=8, quantiles=QS)
    ck = tmp_path / "m.pt"
    torch.save({"model": TSFM(**cfg).state_dict(), "cfg": {"model": cfg, "name": "tiny"}, "step": 0}, ck)
    dfs = [run_naive("seasonal_naive", knmi, "T1", [260], orgs, 48),
           run_naive("persistence", knmi, "T1", [260], orgs, 48),
           run_climatology(knmi, "T1", [260], orgs, 48),
           run_ours(ck, knmi, "T4", [260, 280], orgs, 48, 256, "cpu")]
    df = pd.concat(dfs)
    n = len(orgs) * 48
    assert df.groupby("model").size().to_dict() == {"seasonal_naive": n, "persistence": n, "climatology": n, "ours:tiny@0": 2 * n}
    t = lead_table(df[df.station == 260].assign(task="T1"))
    assert set(t.model) == {"seasonal_naive", "persistence", "climatology", "ours:tiny@0"}
    sn = t[t.model == "seasonal_naive"]
    assert (sn["skill_vs_seasonal_naive_%"].abs() < 1e-9).all()
    # seasonal naive on a clean daily cycle + unit noise: MAE ~ |N(0, 2)| -> ~1.1; climatology knows the cycle: ~0.8-1.0
    assert 0.9 < sn["mae"].mean() < 1.4


def test_lgbm_features_no_leakage_and_fit(knmi):
    pytest.importorskip("lightgbm")
    from baselines.lgbm import StationCache, build_set, features, fit

    sc = StationCache(knmi)
    p = np.array([knmi.pos(pd.Timestamp("2022-03-01 12:00", tz="UTC"))] * 3)
    h = np.array([1, 24, 48])
    for task, n_extra in [("T1", 0), ("T2", 12), ("T3", 11), ("T4", 11 + 8)]:
        X, base = features(task, 260, p, h, knmi, sc)
        # changing anything after the origin (except known-future covariates) must not change the features
        saved = {s: {k: v.copy() for k, v in knmi.values[s].items()} for s in knmi.stations}
        for s in knmi.stations:
            for k in knmi.values[s]:
                knmi.values[s][k][p[0] + 1 :] += 100.0
        sc2 = StationCache(knmi)
        X2, base2 = features(task, 260, p, h, knmi, sc2)
        knmi.values.update(saved)
        pd.testing.assert_frame_equal(X, X2)
        assert np.array_equal(base, base2)
    Xtr, ytr, _ = build_set("T4", knmi, sc, (2010, 2011), leads_per_origin=4)
    Xva, yva, mva = build_set("T4", knmi, sc, (2022, 2022))
    assert len(mva) == 3 * 730 * 48 - 3 * 48 * 0 or len(mva) % 48 == 0
    m = fit(Xtr, ytr, Xva, yva, {"num_leaves": 15, "min_data_in_leaf": 50}, threads=2)
    mae = np.nanmean(np.abs(m.predict(Xva) - yva))
    assert mae < np.nanmean(np.abs(yva))  # beats persistence (predicting zero change)


def test_last_origin_of_test_period_builds(knmi):
    from data_knmi.tasks import TEST_YEARS, build, origins
    last = origins(knmi.index, TEST_YEARS)[-1]
    assert last == pd.Timestamp("2025-12-31 12:00", tz="UTC")
    x, roles, _, y = build("T4", 260, last, knmi, context=256, horizon=48)
    assert x.shape[1] == 304 and np.isnan(y[0, 12:]).all()  # leads past the data are unknown, not missing rows
