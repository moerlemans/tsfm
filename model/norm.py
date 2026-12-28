"""Causal normalization.

Targets and past-only covariates: mean/std of the observed values up to the *end of the
current patch*, then asinh. Known-future covariates: statistics over the whole window
(their future is known). Binary known-future covariates are left unchanged.

Statistics are computed in float64 (cumulative sums over long windows lose precision in fp32);
they are cheap: B*C*L numbers.
"""

import torch

from model.roles import FUTURE


def patch_stats(x: torch.Tensor, patch: int, eps: float, causal: bool = True):
    """x: (..., L) with NaN for missing, L % patch == 0.

    Returns loc, scale, count, each (..., N). With causal=True, patch n uses observed values
    in x[..., : (n+1)*patch]; otherwise all of x. Patches with no observations yet get loc 0, scale 1.
    """
    *lead, L = x.shape
    n = L // patch
    xd = x.double().reshape(*lead, n, patch)
    obs = ~torch.isnan(xd)
    x0 = torch.where(obs, xd, 0.0)
    cnt, s1, s2 = obs.sum(-1).double(), x0.sum(-1), (x0 * x0).sum(-1)
    if causal:
        cnt, s1, s2 = cnt.cumsum(-1), s1.cumsum(-1), s2.cumsum(-1)
    else:
        cnt, s1, s2 = (t.sum(-1, keepdim=True).expand(*lead, n) for t in (cnt, s1, s2))
    has = cnt > 0
    c = cnt.clamp_min(1)
    loc = torch.where(has, s1 / c, 0.0)
    var = (s2 / c - loc * loc).clamp_min(0.0)
    scale = torch.where(has, var.sqrt().clamp_min(eps), 1.0)
    return loc, scale, cnt


def is_binary(x: torch.Tensor) -> torch.Tensor:
    """(..., L) -> (...) True if every observed value is 0 or 1 (and at least one is observed)."""
    obs = ~torch.isnan(x)
    ok = (x == 0) | (x == 1) | ~obs
    return ok.all(-1) & obs.any(-1)


def normalize(x: torch.Tensor, roles: torch.Tensor, patch: int, eps: float):
    """x: (B, C, L) raw values with NaN, roles: (B, C).

    Returns
      z:     (B, C, N, P) float32, asinh-normalized, NaN -> 0
      miss:  (B, C, N, P) float32, 1 where the value is missing
      loc, scale: (B, C, N) float64, per-token statistics (forecast at token n is de-normalized with these)
      count: (B, C, N) number of observed values the stats are based on
    """
    B, C, L = x.shape
    n = L // patch
    loc_c, scale_c, cnt_c = patch_stats(x, patch, eps, causal=True)
    loc_w, scale_w, cnt_w = patch_stats(x, patch, eps, causal=False)
    fut = (roles == FUTURE)[..., None]
    binary = (fut[..., 0] & is_binary(x))[..., None]
    loc = torch.where(fut, loc_w, loc_c)
    scale = torch.where(fut, scale_w, scale_c)
    loc = torch.where(binary, 0.0, loc)
    scale = torch.where(binary, 1.0, scale)
    count = torch.where(fut, cnt_w, cnt_c)

    xp = x.double().reshape(B, C, n, patch)
    miss = torch.isnan(xp)
    z = (xp - loc[..., None]) / scale[..., None]
    z = torch.where(binary[..., None], z, torch.asinh(z))
    z = torch.where(miss, 0.0, z)
    return z.float(), miss.float(), loc, scale, count


def to_normalized(y: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Map raw values y (..., H) into the asinh space of a token with stats loc/scale (...)."""
    return torch.asinh((y.double() - loc[..., None]) / scale[..., None]).float()


def from_normalized(q: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Inverse of to_normalized for predictions q (..., H, Q) -> raw units. sinh is monotone, so quantiles stay quantiles."""
    return (loc[..., None, None] + scale[..., None, None] * torch.sinh(q.double())).float()
