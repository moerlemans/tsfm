import torch

from model.norm import normalize, patch_stats
from model.roles import FUTURE, TARGET


def test_causal_stats_use_no_future():
    torch.manual_seed(0)
    P, L = 8, 64
    x = torch.randn(2, 3, L) * 5 + 3
    x[0, 1, 10:20] = float("nan")
    loc, scale, _ = patch_stats(x, P, eps=1e-3)
    for n in range(L // P):
        past = x[..., : (n + 1) * P].double()
        m = torch.nanmean(past, -1)
        v = torch.nanmean((past - m[..., None]) ** 2, -1)
        assert torch.allclose(loc[..., n], m)
        assert torch.allclose(scale[..., n], v.sqrt().clamp_min(1e-3))


def test_future_change_leaves_past_normalization():
    x = torch.randn(1, 2, 64)
    roles = torch.tensor([[TARGET, FUTURE]])
    z1 = normalize(x, roles, 8, 1e-3)[0]
    x2 = x.clone()
    x2[..., 32:] += 100
    z2 = normalize(x2, roles, 8, 1e-3)[0]
    assert torch.equal(z1[0, 0, :4], z2[0, 0, :4])      # target: causal
    assert not torch.equal(z1[0, 1, :4], z2[0, 1, :4])  # known-future: whole-window stats


def test_binary_future_unchanged_and_large_values_finite():
    x = torch.zeros(1, 2, 32)
    x[0, 1, ::3] = 1
    x[0, 0] = torch.linspace(1e6, 1e6 + 1, 32)
    roles = torch.tensor([[TARGET, FUTURE]])
    z, miss, *_ = normalize(x, roles, 8, 1e-3)
    assert torch.equal(z[0, 1].flatten(), x[0, 1])
    assert torch.isfinite(z).all() and z.abs().max() < 10
