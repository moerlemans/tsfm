import math

import torch

from model.roles import TARGET
from model.tsfm import TSFM, dense_labels
from priors.dataset import PriorBatches
from train.config import load_config

CFG = load_config("configs/test.yaml")


def test_dense_labels():
    y = torch.arange(16.0)[None]
    lab = dense_labels(y, patch=4, horizon=8)
    assert lab.shape == (1, 4, 8)
    assert torch.equal(lab[0, 0], torch.arange(4.0, 12.0))
    assert torch.isnan(lab[0, -1]).all()


def test_prior_batches_shapes():
    it = iter(PriorBatches(CFG["prior"], CFG["model"]["patch"], seed=0))
    for _ in range(5):
        x, roles = next(it)
        B, C, L = x.shape
        assert roles.shape == (B, C) and L % CFG["model"]["patch"] == 0
        assert (roles[:, 0] == TARGET).all()
        assert torch.isfinite(x[~torch.isnan(x)]).all()


def test_overfit_one_batch():
    torch.manual_seed(0)
    m = TSFM(**CFG["model"])
    x, roles = next(iter(PriorBatches(CFG["prior"], CFG["model"]["patch"], seed=3)))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss = m.loss(x, roles)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert math.isfinite(loss.item()) and loss.item() < 0.5 * first, (first, loss.item())


def test_gp_pool_roundtrip_and_prior(tmp_path):
    from priors.gp_pool import GPPool, sample_gp

    g = torch.Generator().manual_seed(0)
    x = sample_gp(4, 256, g)
    assert x.shape == (4, 256) and torch.isfinite(x).all()  # retries: no series dropped
    torch.save(torch.cat([x, sample_gp(4, 256, g)]).half(), tmp_path / "gp_0000.pt")
    pool = GPPool(tmp_path)
    assert len(pool) == 8 and pool.sample(3, 128, g).shape == (3, 128)
    cfg = dict(CFG["prior"], gp_pool=str(tmp_path))
    it = iter(PriorBatches(cfg, CFG["model"]["patch"], seed=0))
    for _ in range(3):
        xb, _ = next(it)
        assert torch.isfinite(xb[~torch.isnan(xb)]).all()
