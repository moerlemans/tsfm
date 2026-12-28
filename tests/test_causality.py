"""Perturbing future inputs must not change past outputs of targets (which see past-only covariates)."""

import torch

from model.roles import FUTURE, PAD, PAST, TARGET


def _batch(B=3, L=96):
    torch.manual_seed(1)
    roles = torch.tensor([[TARGET, TARGET, PAST, FUTURE, PAST], [TARGET, PAST, PAST, FUTURE, FUTURE],
                          [TARGET, FUTURE, PAST, PAD, PAD]])
    x = torch.randn(B, 5, L).cumsum(-1) * 3 + 10
    x[torch.rand_like(x) < 0.05] = float("nan")
    return x, roles


def test_future_of_causal_variates_does_not_leak(tiny):
    x, roles = _batch()
    P = tiny.patch
    for cut_patch in [1, 4, 9]:
        x2 = x.clone()
        causal = (roles == TARGET) | (roles == PAST)
        noise = torch.randn_like(x[..., cut_patch * P :]) * 100
        x2[..., cut_patch * P :] = torch.where(causal[..., None], x[..., cut_patch * P :] + noise, x[..., cut_patch * P :])
        q1, loc1, sc1, _ = tiny(x, roles)
        q2, loc2, sc2, _ = tiny(x2, roles)
        assert torch.allclose(q1[:, :cut_patch], q2[:, :cut_patch], atol=1e-5)
        assert torch.equal(loc1[:, :cut_patch], loc2[:, :cut_patch])
        # sanity: the future tokens do change
        assert not torch.allclose(q1[:, cut_patch:], q2[:, cut_patch:], atol=1e-5)


def test_known_future_may_be_used(tiny):
    x, roles = _batch()
    x2 = x.clone()
    x2[roles == FUTURE] += torch.randn_like(x2[roles == FUTURE]) * 10
    assert not torch.allclose(tiny(x, roles)[0], tiny(x2, roles)[0])


def test_padding_variates_are_ignored(tiny):
    x, roles = _batch()
    x2 = x.clone()
    x2[roles == PAD] = torch.randn_like(x2[roles == PAD]) * 1e3
    assert torch.allclose(tiny(x, roles)[0], tiny(x2, roles)[0], atol=1e-5)


def test_targets_not_seen_by_covariates(tiny):
    """Past-only covariates never attend to targets, so a target's values cannot reach another target
    through a covariate; but they can reach other targets directly (allowed). Check the covariate rule:
    with a single target, its values must not change the past-only tokens' hidden states."""
    x, roles = _batch()
    h1 = tiny.encode(x, roles)[0]
    x2 = x.clone()
    x2[roles == TARGET] += 50
    h2 = tiny.encode(x2, roles)[0]
    cov = (roles == PAST) | (roles == FUTURE)
    assert torch.allclose(h1[cov], h2[cov], atol=1e-5)


def test_predict_rejects_leaky_input(tiny):
    x, roles = _batch()
    try:
        tiny.predict(x, roles, context_len=64, horizon=16)
    except AssertionError:
        return
    raise AssertionError("predict accepted observed future values")


def test_predict_shapes(tiny):
    x, roles = _batch(L=100)
    causal = (roles == TARGET) | (roles == PAST)
    x[..., 70:] = torch.where(causal[..., None], float("nan"), x[..., 70:])
    out = tiny.predict(x, roles, context_len=70, horizon=12)
    assert out.shape == (int((roles == TARGET).sum()), 12, 21)
