import torch

from model.attention import time_mask, variate_mask
from model.roles import FUTURE, PAD, PAST, TARGET


def test_time_mask():
    roles = torch.tensor([[TARGET, PAST, FUTURE]])
    m = time_mask(roles, 4).view(3, 4, 4)
    tril = torch.ones(4, 4, dtype=torch.bool).tril()
    assert torch.equal(m[0], tril) and torch.equal(m[1], tril)
    assert m[2].all()


def test_variate_mask():
    roles = torch.tensor([[TARGET, TARGET, PAST, FUTURE, PAD]])
    m = variate_mask(roles)[0, 0]
    T, F = True, False
    expected = torch.tensor([
        [T, T, T, T, F],  # target -> everything (not pad)
        [T, T, T, T, F],
        [F, F, T, T, F],  # past -> past + future
        [F, F, F, T, F],  # future -> future
        [F, F, F, F, T],  # pad -> only itself
    ])
    assert torch.equal(m, expected)
