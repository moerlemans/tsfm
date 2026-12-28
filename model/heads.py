"""Quantile head and pinball loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.layers import ResidualMLP


class QuantileHead(nn.Module):
    """Token (d) -> (H, Q) quantiles for the next H = K*P steps, non-crossing by construction:
    predict the median, then build the other quantiles via cumulative softplus increments."""

    def __init__(self, d: int, horizon: int, quantiles: list[float]):
        super().__init__()
        q = len(quantiles)
        self.mid = q // 2
        assert abs(quantiles[self.mid] - 0.5) < 1e-9, "quantile list must be symmetric around 0.5"
        self.horizon, self.nq = horizon, q
        self.mlp = ResidualMLP(d, d, horizon * q)

    def forward(self, h):
        raw = self.mlp(h).unflatten(-1, (self.horizon, self.nq)).float()
        m = self.mid
        med = raw[..., m : m + 1]
        # cumulative sums as matmuls with triangular ones: same math, ~50x faster than cumsum over a short
        # last dim on CUDA (measured with train/bench.py). up: prefix sums; down: suffix sums.
        k = self.nq - m - 1
        ones = torch.ones(k, k, device=raw.device, dtype=raw.dtype)
        up = F.softplus(raw[..., m + 1 :]) @ ones.triu()
        down = F.softplus(raw[..., :m]) @ ones.tril()
        return torch.cat([med - down, med, med + up], dim=-1)


def pinball_loss(q: torch.Tensor, y: torch.Tensor, levels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """q (..., Q), y (...), mask (...) bool. Mean over quantiles and over observed positions. fp32."""
    q, y = q.float(), torch.nan_to_num(y.float())
    diff = y[..., None] - q
    loss = torch.maximum(levels * diff, (levels - 1) * diff).mean(-1)
    m = mask.float()
    return (loss * m).sum() / m.sum().clamp_min(1.0)
