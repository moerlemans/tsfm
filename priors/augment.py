"""On-the-fly augmentation: missingness, scale/offset, TSMixup, downsampling."""

import torch

from priors.univariate import _logu


def add_missing(x: torch.Tensor, g, p_point=0.02, p_block=0.3) -> torch.Tensor:
    """Random point NaNs + one contiguous NaN block per series (with prob p_block). x (..., L)."""
    L = x.shape[-1]
    lead = x.shape[:-1]
    x = x.clone()
    x[torch.rand(x.shape, generator=g) < p_point] = float("nan")
    w = _logu(g, lead.numel(), 2, max(3, L // 4)).long().view(lead)
    s = (torch.rand(lead, generator=g) * (L - w).clamp_min(1)).long()
    t = torch.arange(L)
    block = (t >= s[..., None]) & (t < (s + w)[..., None]) & (torch.rand(lead, generator=g) < p_block)[..., None]
    x[block] = float("nan")
    return x


def leading_nan(x: torch.Tensor, g, p=0.3) -> torch.Tensor:
    """Random context lengths: blank out the start of each task (all its variates). x (B, C, L)."""
    B, L = x.shape[0], x.shape[-1]
    k = (torch.rand(B, generator=g) * (L // 2)).long() * (torch.rand(B, generator=g) < p)
    blank = torch.arange(L) < k[:, None]  # (B, L)
    return x.masked_fill(blank[:, None], float("nan"))


def tsmixup(xs: torch.Tensor, g, alpha=1.5) -> torch.Tensor:
    """Dirichlet convex combination of k standardized series. xs (k, L) -> (L,). [from Chronos]"""
    k = xs.shape[0]
    w = torch.distributions.Dirichlet(torch.full((k,), alpha)).sample()
    z = (xs - xs.mean(-1, keepdim=True)) / xs.std(-1, keepdim=True).clamp_min(1e-6)
    return w @ z


def downsample(x: torch.Tensor, factor: int) -> torch.Tensor:
    """Average-pool by an integer factor along time. x (..., L) -> (..., L // factor)."""
    L = x.shape[-1] // factor * factor
    return x[..., :L].unflatten(-1, (-1, factor)).mean(-1)
