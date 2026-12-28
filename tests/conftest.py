import pytest
import torch

from model.tsfm import TSFM

QS = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
      0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99]


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    m = TSFM(patch=8, d_model=32, n_blocks=4, head_dim=16, variate_every=2, horizon_patches=2, quantiles=QS)
    return m.eval()
