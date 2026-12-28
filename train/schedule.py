import math


def lr_at(step: int, base: float, warmup: int, total: int, min_frac: float = 0.1) -> float:
    """Linear warmup, then cosine decay to min_frac * base."""
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * p)))
