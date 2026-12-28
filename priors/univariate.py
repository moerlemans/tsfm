"""Univariate generators. Vectorized over n series; all return (n, L) float32.

A series is a random mixture: trend + seasonality + noise/dynamics + events, then a value-type
transform. GPs come from a pre-generated pool (gp_pool.py) and are mixed in by the dataset.
"""

import math

import torch

HOURLY_PERIODS = [24.0, 168.0, 8766.0]  # day, week, year for an hourly base


def _u(g, *shape, lo=0.0, hi=1.0):
    return lo + (hi - lo) * torch.rand(*shape, generator=g)


def _logu(g, n, lo, hi):
    return torch.exp(_u(g, n, lo=math.log(lo), hi=math.log(hi)))


def trend(n, L, g):
    t = torch.linspace(0, 1, L)[None]
    kind = torch.randint(0, 4, (n,), generator=g)
    lin = _u(g, n, 1, lo=-2, hi=2) * t
    # piecewise linear: 1-3 changepoints, slope changes
    cps = _u(g, n, 3)
    dslope = _u(g, n, 3, lo=-3, hi=3) * (torch.rand(n, 3, generator=g) < 0.6)
    pw = lin + (torch.relu(t[..., None] - cps[:, None]) * dslope[:, None]).sum(-1)
    logi = _u(g, n, 1, lo=-3, hi=3) * torch.sigmoid((t - _u(g, n, 1)) * _logu(g, n, 3, 50)[:, None])
    rw = torch.randn(n, L, generator=g).cumsum(-1) / math.sqrt(L) * _u(g, n, 1, lo=0, hi=2)
    out = torch.stack([lin, pw, logi, rw], 0)
    return out[kind, torch.arange(n)]


def seasonality(n, L, g, periods=None, amp_mod=True):
    """1-3 periods, random harmonics and phase, optional amplitude modulation by a slower component."""
    t = torch.arange(L, dtype=torch.float32)[None]
    out = torch.zeros(n, L)
    k_per = torch.randint(1, 4, (n,), generator=g)
    for j in range(3):
        if periods is None:
            cal = torch.tensor(HOURLY_PERIODS)[torch.randint(0, 3, (n,), generator=g)]
            other = _logu(g, n, 4, 2000)  # non-calendar periods
            per = torch.where(torch.rand(n, generator=g) < 0.6, cal, other)
        else:
            per = torch.tensor(periods)[torch.randint(0, len(periods), (n,), generator=g)]
        comp = torch.zeros(n, L)
        for h in range(1, 4):
            a = torch.randn(n, 1, generator=g) / h * (torch.rand(n, 1, generator=g) < (1.0 if h == 1 else 0.5))
            ph = _u(g, n, 1, hi=2 * math.pi)
            comp += a * torch.sin(2 * math.pi * h * t / per[:, None] + ph)
        if amp_mod:
            slow = _logu(g, n, 200, 20000)[:, None]
            mod = 1 + _u(g, n, 1, hi=0.8) * torch.sin(2 * math.pi * t / slow + _u(g, n, 1, hi=6.3))
            comp = comp * torch.where(torch.rand(n, 1, generator=g) < 0.4, mod, torch.ones(1))
        out += comp * (j < k_per)[:, None]
    return out


def ar_noise(n, L, g, p_max=3, burn_in=256):
    """Stable AR(p) with Student-t innovations and optional heteroscedasticity.

    Filtered in the frequency domain, X(w) = E(w) / A(w) with A(z) = prod_i (1 - r_i z), instead of a
    Python loop over time (which cost ~50 ms per call). The FFT filter is circular; the burn-in
    absorbs the wrap-around, since |r_i| <= 0.95 decays to ~2e-6 within 256 steps.
    """
    roots = _u(g, n, p_max, lo=-0.95, hi=0.95) * (torch.rand(n, p_max, generator=g) < 0.7)
    T = L + burn_in
    df = _u(g, n, 1, lo=2.5, hi=30)
    chi2 = torch.distributions.Chi2(df).sample((T,))[..., 0].T  # global RNG (seeded per worker)
    e = torch.randn(n, T, generator=g) / torch.sqrt(chi2 / df)
    hetero = torch.rand(n, 1, generator=g) < 0.3
    vol = torch.exp(0.5 * seasonality(n, T, g, amp_mod=False).clamp(-3, 3))
    e = torch.where(hetero, e * vol, e)
    z = torch.exp(-2j * math.pi * torch.fft.rfftfreq(T))  # e^{-iw}
    A = (1 - roots[..., None].to(torch.complex64) * z).prod(1)  # (n, F)
    x = torch.fft.irfft(torch.fft.rfft(e) / A, n=T)[:, burn_in:]
    return x / x.std(-1, keepdim=True).clamp_min(1e-6)


def events(n, L, g):
    """Level shifts, Markov regime switches (two-state), spikes/bumps."""
    out = torch.zeros(n, L)
    t = torch.arange(L)[None]
    # level shifts
    n_shift = torch.randint(0, 3, (n,), generator=g)
    for j in range(2):
        pos = torch.randint(0, L, (n, 1), generator=g)
        out += (t >= pos) * torch.randn(n, 1, generator=g) * (j < n_shift)[:, None]
    # regime switch
    p_sw = _logu(g, n, 1e-3, 3e-2)[:, None]
    sw = (torch.rand(n, L, generator=g) < p_sw).cumsum(-1) % 2
    out += sw * torch.randn(n, 1, generator=g) * (torch.rand(n, 1, generator=g) < 0.2)
    # spikes
    spikes = (torch.rand(n, L, generator=g) < _logu(g, n, 1e-4, 1e-2)[:, None]) * torch.randn(n, L, generator=g) * 4
    out += spikes * (torch.rand(n, 1, generator=g) < 0.3)
    return out


def value_type(x, g):
    """Mostly real-valued; some non-negative, zero-inflated/intermittent, or counts."""
    n = x.shape[0]
    kind = torch.multinomial(torch.tensor([0.75, 0.1, 0.08, 0.07]), n, replacement=True, generator=g)[:, None]
    z = (x - x.mean(-1, keepdim=True)) / x.std(-1, keepdim=True).clamp_min(1e-6)
    nonneg = torch.nn.functional.softplus(z)
    thr = _u(g, n, 1, lo=0.0, hi=1.5)
    zinf = torch.where(z > thr, z - thr, torch.zeros(()))
    rate = torch.nn.functional.softplus(z) * _logu(g, n, 0.3, 20)[:, None]
    counts = torch.poisson(rate, generator=g)
    return torch.where(kind == 0, x, torch.where(kind == 1, nonneg, torch.where(kind == 2, zinf, counts)))


def sample_univariate(n: int, L: int, g: torch.Generator, gp=None, p_gp: float = 0.3) -> torch.Tensor:
    """gp: optional GPPool. With probability p_gp a series gets a GP component (KernelSynth) added,
    and in half of those cases the GP replaces the other components entirely."""
    w = _u(g, 4, n, 1) * (torch.rand(4, n, 1, generator=g) < torch.tensor([0.6, 0.8, 0.9, 0.3])[:, None, None])
    x = w[0] * trend(n, L, g) + w[1] * 2 * seasonality(n, L, g) + (0.05 + w[2]) * ar_noise(n, L, g) + w[3] * events(n, L, g)
    if gp is not None and L <= gp.length:
        use = torch.rand(n, 1, generator=g) < p_gp
        only = use & (torch.rand(n, 1, generator=g) < 0.5)
        sample = torch.zeros(n, L)
        if use.any():  # crop GPs only for the series that use them (~30%)
            sample[use[:, 0]] = 2 * gp.sample(int(use.sum()), L, g)
        x = torch.where(only, sample, x + use * sample)
    x = value_type(x, g)
    scale, offset = _logu(g, n, 1e-2, 1e3)[:, None], torch.randn(n, 1, generator=g) * _logu(g, n, 1e-2, 1e3)[:, None]
    return (x * scale + offset).float()


def weather_like(n: int, L: int, g: torch.Generator, gp=None) -> torch.Tensor:
    """Weather-aware ingredient: daily cycle whose amplitude follows a yearly cycle, plus a
    yearly mean cycle and AR weather noise. This injects domain knowledge into the prior."""
    t = torch.arange(L, dtype=torch.float32)[None] + _u(g, n, 1, hi=8766)
    yearly = torch.sin(2 * math.pi * t / 8766 + _u(g, n, 1, hi=6.3))
    amp = _u(g, n, 1, lo=0.5, hi=3) * (1 + _u(g, n, 1, hi=0.9) * yearly)
    daily = amp * torch.sin(2 * math.pi * t / 24 + _u(g, n, 1, hi=6.3))
    x = _u(g, n, 1, lo=0, hi=8) * yearly + daily + _u(g, n, 1, lo=0.5, hi=3) * ar_noise(n, L, g)
    if gp is not None and L <= gp.length:  # smooth synoptic-scale variability
        use = torch.rand(n, generator=g) < 0.5
        if use.any():
            x[use] = x[use] + _u(g, int(use.sum()), 1, hi=4) * gp.sample(int(use.sum()), L, g)
    return x * _logu(g, n, 0.3, 30)[:, None] + torch.randn(n, 1, generator=g) * 10
