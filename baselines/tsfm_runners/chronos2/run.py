"""Chronos-2 (Amazon). Known-future covariates go in past_covariates (history) + future_covariates.

    PYTHONPATH=. ~/.venvs/tsfm-chronos2/bin/python -m baselines.tsfm_runners.chronos2.run --task T1
"""

import numpy as np
from chronos import Chronos2Pipeline

from baselines.tsfm_runners.common import DEVICE, run, split_roles
from eval.forecasts import QUANTILES

pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map=DEVICE)


def forecast(built, context, horizon):
    inputs = []
    for x, roles, names, _ in built:
        tgt, past, fut = split_roles(x, roles, context)
        pn = [n for n, r in zip(names, roles) if r == 2]
        fn = [n for n, r in zip(names, roles) if r == 3]
        item = {"target": tgt}
        if len(pn) or len(fn):
            item["past_covariates"] = {**{n: v for n, v in zip(pn, past)}, **{n: v[:context] for n, v in zip(fn, fut)}}
        if len(fn):
            item["future_covariates"] = {n: v[context:] for n, v in zip(fn, fut)}
        inputs.append(item)
    q, _ = pipe.predict_quantiles(inputs, prediction_length=horizon, quantile_levels=QUANTILES)
    return np.stack([qi[0].numpy() for qi in q]), QUANTILES


if __name__ == "__main__":
    run("chronos-2", forecast)
