"""Timestral (Mistral). Default settings (symmetric averaging + non-negative clipping on).

    PYTHONPATH=. ~/.venvs/tsfm-timestral/bin/python -m baselines.tsfm_runners.timestral.run --size 209M --task T1
"""

import sys

import numpy as np
from timestral import TimestralForecaster

from baselines.tsfm_runners.common import DEVICE, run, split_roles

size = sys.argv.pop(sys.argv.index("--size") + 1) if "--size" in sys.argv else "209M"
if "--size" in sys.argv:
    sys.argv.remove("--size")
model = TimestralForecaster.from_pretrained(f"mistralai/Timestral-{size}", device=DEVICE)


def forecast(built, context, horizon):
    parts = [split_roles(x, r, context) for x, r, _, _ in built]
    tgt = np.stack([p[0] for p in parts])
    past = np.stack([p[1] for p in parts]) if parts[0][1].shape[0] else None
    fut = np.stack([p[2] for p in parts]) if parts[0][2].shape[0] else None
    f = model.forecast(tgt, horizon, past_covariates=past, known_covariates=fut)
    q = f.quantiles[:, 0]
    return (q.cpu().numpy() if hasattr(q, "cpu") else np.asarray(q)), f.quantile_levels


if __name__ == "__main__":
    run(f"timestral-{size}", forecast)
