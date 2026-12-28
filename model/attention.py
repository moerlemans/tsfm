"""Attention with role masks.

Time attention (within a variate): targets and past-only covariates causal, known-future bidirectional.
Variate attention (same patch index, no positions):
  target -> everything; past-only -> past-only + known-future; known-future -> known-future.
Masks are boolean, True = may attend. Every token may always attend to itself (no empty rows).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.roles import FUTURE, PAST, TARGET

# VARIATE_RULE[q_role][k_role]
_VARIATE_RULE = torch.zeros(4, 4, dtype=torch.bool)
_VARIATE_RULE[TARGET, [TARGET, PAST, FUTURE]] = True
_VARIATE_RULE[PAST, [PAST, FUTURE]] = True
_VARIATE_RULE[FUTURE, FUTURE] = True


def time_mask(roles: torch.Tensor, n: int) -> torch.Tensor:
    """roles (B, C) -> (B*C, 1, N, N)."""
    B, C = roles.shape
    causal = torch.ones(n, n, dtype=torch.bool, device=roles.device).tril()
    bidir = (roles == FUTURE)[..., None, None]
    m = causal | bidir  # (B, C, N, N)
    return m.reshape(B * C, 1, n, n)


def variate_mask(roles: torch.Tensor) -> torch.Tensor:
    """roles (B, C) -> (B, 1, C, C)."""
    rule = _VARIATE_RULE.to(roles.device)
    m = rule[roles[:, :, None], roles[:, None, :]]  # (B, C, C)
    eye = torch.eye(roles.shape[1], dtype=torch.bool, device=roles.device)
    return (m | eye)[:, None]


def rope_cache(n: int, head_dim: int, device, base: float = 10000.0):
    inv = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim)
    ang = torch.arange(n, device=device).float()[:, None] * inv[None]
    return ang.cos(), ang.sin()  # (N, hd/2)


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, d: int, head_dim: int):
        super().__init__()
        assert d % head_dim == 0
        self.h, self.hd = d // head_dim, head_dim
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)

    def forward(self, x, mask, rope=None):
        T, S, d = x.shape
        q, k, v = self.qkv(x).view(T, S, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(T, S, d))
