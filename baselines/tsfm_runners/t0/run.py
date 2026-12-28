"""t0-gamma (The Forecasting Company). Past-only covariates as HISTORICAL rows (WITHHELD over the
horizon, like targets); known-future as FUTURE rows. The t0 README recommends four test-time adjustments;
symmetric averaging is on, the other three do not apply to temperature.

    PYTHONPATH=. ~/.venvs/tsfm-t0/bin/python -m baselines.tsfm_runners.t0.run --task T1
"""

import numpy as np
import torch
from t0.data import TimeSeries
from t0.torch import T0Forecaster
from t0.types import MaskType, VariateType

from baselines.tsfm_runners.common import DEVICE, run, split_roles
from eval.forecasts import QUANTILES

model = T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma").to(DEVICE).eval()


def to_series(tgt, past, fut, horizon, gid):
    rows, mask, kind = [], [], []
    for block, k in ((tgt, VariateType.TARGET), (past, VariateType.HISTORICAL)):
        for v in block:
            vals = np.concatenate([v, np.zeros(horizon, np.float32)])
            m = np.concatenate([np.where(np.isnan(v), MaskType.MISSING, MaskType.VALID), np.full(horizon, MaskType.WITHHELD)])
            rows.append(np.nan_to_num(vals)); mask.append(m); kind.append(k)
    for v in fut:
        rows.append(np.nan_to_num(v)); mask.append(np.where(np.isnan(v), MaskType.MISSING, MaskType.VALID)); kind.append(VariateType.FUTURE)
    n, w = len(rows), len(rows[0])
    return TimeSeries(
        variates=torch.tensor(np.stack(rows), dtype=torch.float32),
        mask=torch.tensor(np.stack(mask), dtype=torch.int8),
        group_ids=torch.full((n, w), gid, dtype=torch.int64),
        variate_type=torch.tensor(np.array(kind)[:, None].repeat(w, 1), dtype=torch.int64),
    )


def forecast(built, context, horizon):
    series, first_rows, row = [], [], 0
    for i, (x, roles, _, _) in enumerate(built):
        tgt, past, fut = split_roles(x, roles, context)
        series.append(to_series(tgt, past, fut, horizon, i))
        first_rows.append(row)
        row += tgt.shape[0]
    q = model.predict(TimeSeries.batch(series), horizon, QUANTILES, symmetric_averaging=True)
    return q.quantiles.cpu().numpy()[first_rows], q.quantile_levels  # TimeSeries input: (target_rows, H, Q)


if __name__ == "__main__":
    run("t0-gamma", forecast)
