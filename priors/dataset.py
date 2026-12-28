"""IterableDataset that yields whole batches of synthetic tasks.

Each batch has one (C, L): B = tokens_per_batch // (C * L / P), so every batch is about the
same number of tokens. Runs in DataLoader workers (batch_size=None), each with its own seed.
Univariate batches (C = 1) are generated in one vectorized call; multivariate groups one by one.
"""

from pathlib import Path

import torch
from torch.utils.data import IterableDataset, get_worker_info

from model.roles import TARGET
from priors.augment import add_missing, leading_nan
from priors.multivariate import sample_group
from priors.roles import sample_roles
from priors.gp_pool import GPPool
from priors.univariate import sample_univariate, weather_like
from train.config import data_dir


class PriorBatches(IterableDataset):
    def __init__(self, cfg: dict, patch: int, seed: int = 0):
        self.cfg, self.patch, self.seed = cfg, patch, seed
        self.gp = None  # opened lazily in each worker (memory-mapped)

    def sample_batch(self, g: torch.Generator):
        c, P = self.cfg, self.patch
        phase = c["phase"]
        univariate = phase == 1 or bool(torch.rand(1, generator=g) < c.get("p_univariate", 0.0))
        C = 1 if univariate else int(torch.randint(c["n_variates"][0], c["n_variates"][1] + 1, (1,), generator=g))
        lo, hi = c["length"][0] // P, c["length"][1] // P
        L = int(torch.randint(lo, hi + 1, (1,), generator=g)) * P
        B = max(1, c["tokens_per_batch"] // (C * L // P))
        if C == 1:
            weather = torch.rand(B, 1, generator=g) < c.get("p_weather", 0.15)
            x = torch.where(weather, weather_like(B, L, g, self.gp), sample_univariate(B, L, g, self.gp))[:, None]
            roles = torch.full((B, 1), TARGET)
        else:
            roles = torch.stack([sample_roles(C, phase, g) for _ in range(B)])
            x = torch.stack([sample_group(r, L, g, c.get("noise_covariate_frac", 0.2), self.gp) for r in roles])
        x = add_missing(x, g, c["missing_point"], c["missing_block"])
        x = leading_nan(x, g)
        return x, roles

    def __iter__(self):
        info = get_worker_info()
        wid = 0 if info is None else info.id
        torch.set_num_threads(1)
        if self.cfg.get("gp_pool") and self.gp is None:
            path = Path(self.cfg["gp_pool"])
            self.gp = GPPool(path if path.is_absolute() else data_dir() / path)
        torch.manual_seed(self.seed * 1000 + wid)  # torch.distributions use the global RNG
        g = torch.Generator().manual_seed(self.seed * 1000 + wid)
        while True:
            yield self.sample_batch(g)
