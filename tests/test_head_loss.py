import torch

from model.heads import QuantileHead, pinball_loss
from tests.conftest import QS


def test_quantiles_monotone():
    torch.manual_seed(0)
    head = QuantileHead(16, 10, QS)
    with torch.no_grad():
        for p in head.parameters():
            p.mul_(50)  # large weights: still non-crossing by construction
    q = head(torch.randn(100, 16))
    assert (q.diff(dim=-1) >= 0).all()


def test_pinball_matches_definition():
    lv = torch.tensor([0.1, 0.5, 0.9])
    q = torch.tensor([[0.0, 1.0, 2.0]])
    y = torch.tensor([1.5])
    # 0.1*(1.5) ; 0.5*(0.5) ; (0.9-1)*(-0.5)
    expected = (0.15 + 0.25 + 0.05) / 3
    assert torch.isclose(pinball_loss(q, y, lv, torch.tensor([True])), torch.tensor(expected))
    assert pinball_loss(q, y, lv, torch.tensor([False])) == 0


def test_pinball_minimized_by_true_quantile():
    torch.manual_seed(0)
    y = torch.randn(20000)
    lv = torch.tensor([0.9])
    mask = torch.ones_like(y, dtype=torch.bool)
    losses = [pinball_loss(torch.full((20000, 1), c), y, lv, mask) for c in (0.0, 1.2816, 2.5)]
    assert losses[1] < losses[0] and losses[1] < losses[2]
