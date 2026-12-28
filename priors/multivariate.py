"""Multivariate synthesizer. Builds a (C, L) group given roles.

Structure first, roles second: we generate latent drivers, then fill each variate according to its role:
  - known-future covariates: calendar-like sin/cos at random periods, or smooth deterministic signals
  - past-only covariates: univariate draws, factor-driven series, or pure noise
  - targets: shared latent factors, lead-lag (advection) copies of a driver, and/or f(lagged covariates)
"""

import math

import torch

from model.roles import FUTURE, PAST, TARGET
from priors.univariate import _logu, _u, sample_univariate, seasonality, weather_like


def calendar_covariates(k: int, L: int, g):
    """sin/cos pairs at random (mostly calendar) periods, with a random phase origin."""
    t = torch.arange(L, dtype=torch.float32)[None] + _u(g, 1, 1, hi=10000)
    per = torch.tensor([24.0, 168.0, 8766.0])[torch.randint(0, 3, (k,), generator=g)]
    per = torch.where(torch.rand(k, generator=g) < 0.7, per, _logu(g, k, 6, 3000))
    ang = 2 * math.pi * t / per[:, None]
    return torch.where(torch.rand(k, 1, generator=g) < 0.5, torch.sin(ang), torch.cos(ang))


def random_mlp(z: torch.Tensor, g, hidden=16) -> torch.Tensor:
    """z (k, L) -> (L,) through a small random MLP."""
    k = z.shape[0]
    zs = (z - z.mean(-1, keepdim=True)) / z.std(-1, keepdim=True).clamp_min(1e-6)
    w1 = torch.randn(hidden, k, generator=g) / math.sqrt(k)
    w2 = torch.randn(hidden, generator=g) / math.sqrt(hidden)
    return w2 @ torch.tanh(w1 @ zs)


def lag(x, l):
    """Shift right by l (>=0): out[t] = x[t - l], edge-padded."""
    if l == 0:
        return x
    return torch.cat([x[..., :1].expand(*x.shape[:-1], l), x[..., :-l]], dim=-1)


def standardize(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)


def sample_group(roles: torch.Tensor, L: int, g: torch.Generator, noise_cov_frac: float = 0.2, gp=None) -> torch.Tensor:
    C = roles.shape[0]
    out = torch.zeros(C, L)
    fut, past, tgt = (roles == FUTURE), (roles == PAST), (roles == TARGET)
    nf, np_, nt = int(fut.sum()), int(past.sum()), int(tgt.sum())

    if nt == C == 1:  # univariate task
        weather = torch.rand(1, generator=g) < 0.15
        return weather_like(1, L, g, gp) if weather else sample_univariate(1, L, g, gp)

    # known-future: calendar signals, smooth seasonal signals, or non-periodic "forecast-like" series (an NWP
    # forecast / schedule). Pilot 2 (2026-12-14) learned to ignore covariates when all of them were periodic:
    # periodic covariates are redundant with the target's own history, so there was nothing to gain from them.
    if nf:
        cal = calendar_covariates(nf, L, g)
        smooth = seasonality(nf, L, g)
        free = standardize(sample_univariate(nf, L, g, gp))
        kind = torch.rand(nf, 1, generator=g)
        out[fut] = torch.where(kind < 0.35, cal, torch.where(kind < 0.5, smooth, free))

    # latent drivers shared by the group
    n_fac = int(torch.randint(1, 4, (1,), generator=g))
    factors = standardize(torch.cat([sample_univariate(n_fac, L, g, gp), weather_like(1, L, g, gp)]))

    # past-only: factor loadings + noise, some pure noise
    if np_:
        lam = torch.randn(np_, n_fac + 1, generator=g)
        pc = lam @ factors + _u(g, np_, 1, lo=0.1, hi=1) * torch.randn(np_, L, generator=g)
        noise_only = torch.rand(np_, 1, generator=g) < noise_cov_frac
        pc = torch.where(noise_only, standardize(sample_univariate(np_, L, g, gp)), pc)
        out[past] = pc

    # radiative structure: a clear-sky-like known-future covariate (non-negative daily
    # bump, yearly-modulated), a cloud-fraction past covariate, and targets heated by lag(sun) * (1 - cloud)
    rad = None
    if nf and torch.rand(1, generator=g) < 0.4:
        t = torch.arange(L, dtype=torch.float32) + _u(g, 1, hi=8766)[0]
        yearly = torch.sin(2 * math.pi * t / 8766 + _u(g, 1, hi=6.3)[0])
        sun = torch.relu(torch.sin(2 * math.pi * t / 24 + _u(g, 1, hi=6.3)[0]) + 0.3 * yearly) * (1 + 0.5 * yearly)
        fi = torch.nonzero(fut)[0, 0]
        out[fi] = sun
        cloud = torch.zeros(L)
        if np_:
            cloud = torch.sigmoid(1.5 * factors[int(torch.randint(0, n_fac + 1, (1,), generator=g))] + torch.randn(1, generator=g))
            out[torch.nonzero(past)[0, 0]] = cloud
        rad = (sun, cloud)

    # targets: mixture of factor model, lead-lag advection, covariate->target
    covs = out[fut | past]
    pos = torch.randn(nt, 2, generator=g)  # random "station" positions
    vel = torch.randn(2, generator=g) * _logu(g, 1, 1, 30)
    driver = factors[-1]
    tg = []
    for i in range(nt):
        # factor part down-weighted at random, so some targets are mostly explained by covariates
        parts = [_u(g, 1, lo=0.2, hi=1.5) * (torch.randn(n_fac + 1, generator=g) @ factors) / math.sqrt(n_fac + 1)]
        if torch.rand(1, generator=g) < 0.5:  # advection: y_s(t) = g(t - <x_s, v>)
            delay = int((pos[i] @ vel).abs().clamp(max=L // 4))
            parts.append(_u(g, 1, lo=0.5, hi=2) * lag(driver, delay))
        if covs.shape[0] and torch.rand(1, generator=g) < 0.85:  # covariate -> target, random lag
            k = int(torch.randint(1, min(covs.shape[0], 4) + 1, (1,), generator=g))
            idx = torch.randperm(covs.shape[0], generator=g)[:k]
            # lags up to ~1.5 horizons (log-uniform): past-only covariates become leading indicators
            # (in an early pilot, lags of 0-24 steps gave almost no signal over a 128-step horizon)
            l = min(int(_logu(g, 1, 1, 193)) - 1, L // 2)
            z = lag(covs[idx], l)
            f = (torch.randn(k, generator=g) @ standardize(z)) if torch.rand(1, generator=g) < 0.5 else random_mlp(z, g)
            parts.append(_u(g, 1, lo=0.5, hi=3) * standardize(f))
        if rad is not None and torch.rand(1, generator=g) < 0.8:
            heat = lag(rad[0], int(torch.randint(1, 4, (1,), generator=g))) * (1 - _u(g, 1, lo=0.3, hi=0.9) * rad[1])
            parts.append(_u(g, 1, lo=1, hi=4) * standardize(heat))
        y = sum(parts) + _u(g, 1, lo=0.05, hi=0.5) * torch.randn(L, generator=g)
        tg.append(y * _logu(g, 1, 0.1, 100) + torch.randn(1, generator=g) * 50)
    out[tgt] = torch.stack(tg)
    # not implemented: sparse stable VAR(p) groups.
    return out
