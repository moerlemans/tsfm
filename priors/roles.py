"""Random roles per task."""

import torch

from model.roles import FUTURE, PAST, TARGET


def sample_roles(C: int, phase: int, g: torch.Generator) -> torch.Tensor:
    """(C,) roles by prior.phase. 1: one target. 2: one target + covariates. 3: 1..C targets + covariates.
    The first variate is always a target."""
    if phase == 1 or C == 1:
        return torch.full((C,), TARGET)
    if phase == 2:
        n_tgt = 1
    else:
        n_tgt = int(torch.randint(1, C + 1, (1,), generator=g)) if torch.rand(1, generator=g) < 0.5 else 1
    rest = C - n_tgt
    n_fut = int(torch.randint(0, rest + 1, (1,), generator=g))
    roles = torch.tensor([TARGET] * n_tgt + [FUTURE] * n_fut + [PAST] * (rest - n_fut))
    return roles
