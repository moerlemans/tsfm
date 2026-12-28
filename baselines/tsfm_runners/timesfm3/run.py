"""TimesFM-3 (Google). Predicts quantiles 0.1-0.9 only; tails are extrapolated in common.map_quantiles.

    PYTHONPATH=. ~/.venvs/tsfm-timesfm3/bin/python -m baselines.tsfm_runners.timesfm3.run --task T1
"""

import os

import numpy as np
from timesfm3 import TimesFM3Forecaster

from baselines.tsfm_runners.common import DEVICE, run, split_roles

model = TimesFM3Forecaster.from_pretrained("google/timesfm-3.0-pytorch", device=DEVICE)
LEVELS = model.config.quantiles
SYM = os.environ.get("TIMESFM_SYM") == "1"  # symmetric averaging (TimesFM3Evaluator default); off for the reported runs, TIMESFM_SYM=1 for a check


def forecast(built, context, horizon):
    ctx, po, pf = [], [], []
    for x, roles, _, _ in built:
        tgt, past, fut = split_roles(x, roles, context)
        ctx.append(tgt)
        po.append(past if past.shape[0] else None)
        pf.append(fut if fut.shape[0] else None)
    outs = list(model.predict_batch(ctx, horizon, past_only_covariates=po, past_future_covariates=pf, return_quantiles=True,
                              use_symmetric_averaging=SYM))
    q = np.stack([np.atleast_3d(o.quantiles)[0] if np.ndim(o.quantiles) == 3 else o.quantiles for o in outs])
    return q[:, :horizon, -len(LEVELS):], LEVELS


if __name__ == "__main__":
    run("timesfm-3-sym" if SYM else "timesfm-3", forecast)
