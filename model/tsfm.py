"""The model: patch embedding -> transformer (time attention every block, variate attention every
k-th block) -> dense multi-horizon quantile head on target tokens."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.attention import Attention, rope_cache, time_mask, variate_mask
from model.heads import QuantileHead, pinball_loss
from model.layers import ResidualMLP, SwiGLU
from model.norm import from_normalized, normalize, to_normalized
from model.roles import PAST, TARGET


class Block(nn.Module):
    def __init__(self, d, head_dim, mlp_ratio, variate: bool):
        super().__init__()
        self.n1, self.attn = nn.RMSNorm(d), Attention(d, head_dim)
        self.variate = variate
        if variate:
            self.nv, self.vattn = nn.RMSNorm(d), Attention(d, head_dim)
        self.n2, self.mlp = nn.RMSNorm(d), SwiGLU(d, mlp_ratio)

    def forward(self, x, tmask, vmask, rope):
        B, C, N, d = x.shape
        x = x + self.attn(self.n1(x).reshape(B * C, N, d), tmask, rope).view(B, C, N, d)
        if self.variate:
            xv = self.nv(x).transpose(1, 2).reshape(B * N, C, d)
            x = x + self.vattn(xv, vmask, None).view(B, N, C, d).transpose(1, 2)
        return x + self.mlp(self.n2(x))


class TSFM(nn.Module):
    def __init__(self, patch=32, d_model=192, n_blocks=8, head_dim=64, mlp_ratio=4, variate_every=4,
                 horizon_patches=4, quantiles=(0.1, 0.5, 0.9), norm_eps=1e-3):
        super().__init__()
        self.patch, self.K, self.eps, self.head_dim = patch, horizon_patches, norm_eps, head_dim
        self.register_buffer("levels", torch.tensor(quantiles, dtype=torch.float32), persistent=False)
        self.embed = ResidualMLP(2 * patch, d_model, d_model)
        self.blocks = nn.ModuleList(
            Block(d_model, head_dim, mlp_ratio, variate=(i + 1) % variate_every == 0) for i in range(n_blocks)
        )
        self.norm = nn.RMSNorm(d_model)
        self.head = QuantileHead(d_model, horizon_patches * patch, list(quantiles))
        self.apply(self._init)
        # A flat patch normalizes to exactly 0; with zero biases its token stays the zero vector, where RMSNorm's
        # gradient is 1/sqrt(eps) per norm and compounds to ~1e20 (seen in early benchmark runs). Small random embedding
        # biases make the zero-input token a generic vector from step 0.
        for lin in (self.embed.skip, self.embed.fc1, self.embed.fc2):
            nn.init.normal_(lin.bias, std=0.02)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    @property
    def horizon(self):
        return self.K * self.patch

    def encode(self, x, roles):
        """x (B, C, L) raw with NaN, L % P == 0; roles (B, C). Returns hidden (B, C, N, d) and norm stats."""
        B, C, L = x.shape
        z, miss, loc, scale, count = normalize(x, roles, self.patch, self.eps)
        h = self.embed(torch.cat([z, miss], dim=-1))
        N = h.shape[2]
        tmask, vmask = time_mask(roles, N), variate_mask(roles).repeat_interleave(N, dim=0)
        rope = rope_cache(N, self.head_dim, x.device)
        for blk in self.blocks:
            h = blk(h, tmask, vmask, rope)
        return self.norm(h), loc, scale, count

    def forward(self, x, roles):
        """Dense forecast for every target token. Returns q (M, N, H, Q) in normalized space,
        and loc/scale/count (M, N) for the M target variates in the batch (row-major over B, C)."""
        h, loc, scale, count = self.encode(x, roles)
        sel = roles == TARGET
        return self.head(h[sel]), loc[sel], scale[sel], count[sel]

    def loss(self, x, roles):
        """Dense multi-horizon pinball loss: token n predicts steps (n+1)P ... (n+1+K)P - 1."""
        q, loc, scale, count = self(x, roles)
        y = dense_labels(x[roles == TARGET], self.patch, self.horizon)  # (M, N, H)
        yn = to_normalized(y, loc, scale)
        mask = ~torch.isnan(y) & (count > 0)[..., None]
        return pinball_loss(q, yn, self.levels, mask)

    @torch.no_grad()
    def predict(self, x, roles, context_len: int, horizon: int):
        """Forecast from a forecast origin.

        x (B, C, T): targets/past-only covariates must be NaN after context_len (checked);
        known-future covariates may be filled up to T >= context_len + horizon.
        Returns raw-unit quantiles (M, horizon, Q) for the target variates.
        """
        assert horizon <= self.horizon
        causal = (roles == TARGET) | (roles == PAST)
        assert torch.isnan(x[..., context_len:][causal]).all(), "leakage: observed future values in a causal variate"
        P = self.patch
        left = (-context_len) % P
        T = x.shape[-1] + left
        right = (-T) % P
        xp = F.pad(x, (left, right), value=float("nan"))
        last = (context_len + left) // P - 1
        q, loc, scale, _ = self(xp, roles)
        out = from_normalized(q[:, last], loc[:, last], scale[:, last])
        return out[:, :horizon]


def dense_labels(y: torch.Tensor, patch: int, horizon: int) -> torch.Tensor:
    """y (M, L) -> (M, N, horizon): row n holds y[(n+1)P : (n+1)P + horizon], NaN past the end."""
    yp = F.pad(y, (0, horizon), value=float("nan"))
    return yp.unfold(-1, horizon, patch)[:, 1:]


def build_model(cfg_model: dict) -> TSFM:
    return TSFM(**cfg_model)
