"""KernelSynth-style GP pool [from Chronos].

Composite kernels (RBF, periodic, linear, rational quadratic, combined by + and *), sampled with
batched Cholesky and stored as fp16 shards. This is an offline job (run on GPU when it is free):

    uv run python -m priors.gp_pool --n 200000 --length 2048 --out $TSFM_DATA/gp_pool
"""

import argparse
import math
from pathlib import Path

import torch


def k_rbf(t, ls):
    return torch.exp(-0.5 * (t[:, :, None] - t[:, None, :]) ** 2 / ls[:, None, None] ** 2)


def k_periodic(t, ls, per):
    d = (t[:, :, None] - t[:, None, :]).abs()
    return torch.exp(-2 * torch.sin(math.pi * d / per[:, None, None]) ** 2 / ls[:, None, None] ** 2)


def k_linear(t, c):
    return (t[:, :, None] - c[:, None, None]) * (t[:, None, :] - c[:, None, None])


def k_rq(t, ls, a):
    d2 = (t[:, :, None] - t[:, None, :]) ** 2
    return (1 + d2 / (2 * a[:, None, None] * ls[:, None, None] ** 2)) ** (-a[:, None, None])


def random_kernel(t, g):
    b = t.shape[0]
    u = lambda lo, hi: torch.exp(torch.empty(b).uniform_(math.log(lo), math.log(hi), generator=g))
    bank = [
        lambda: k_rbf(t, u(0.01, 0.5)),
        lambda: k_periodic(t, u(0.3, 3), torch.tensor([24, 168, 8766, 12, 48], dtype=torch.float32)[torch.randint(0, 5, (b,), generator=g)] / t.shape[1]),
        lambda: 0.3 * k_linear(t, torch.rand(b, generator=g)),
        lambda: k_rq(t, u(0.01, 0.5), u(0.1, 10)),
    ]
    k = bank[int(torch.randint(0, 4, (1,), generator=g))]()
    for _ in range(int(torch.randint(0, 3, (1,), generator=g))):
        other = bank[int(torch.randint(0, 4, (1,), generator=g))]()
        k = k + other if torch.rand(1, generator=g) < 0.5 else k * other
    return k


@torch.no_grad()
def sample_gp(b: int, L: int, g: torch.Generator, device="cpu", jitters=(1e-4, 1e-3, 1e-2)) -> torch.Tensor:
    """(b, L) GP samples. One random composite kernel per call, with per-series hyperparameters.

    Each kernel is scaled to unit mean variance; series whose Cholesky fails are retried with 10x more
    jitter instead of being dropped (dropping them would bias the pool against smooth kernels).
    The jitter adds white noise of std sqrt(jitter): at most 0.1 at the last retry.
    """
    t = torch.linspace(0, 1, L)[None].expand(b, L)
    K = random_kernel(t, g).to(device, torch.float64)
    K = K / K.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)[:, None, None]
    z = torch.randn(b, L, 1, generator=g).to(device, torch.float64)
    out = torch.full((b, L), float("nan"), dtype=torch.float64, device=device)
    todo = torch.arange(b, device=device)
    eye = torch.eye(L, device=device, dtype=torch.float64)
    for j in jitters:
        Lc, info = torch.linalg.cholesky_ex(K[todo] + j * eye)
        ok = info == 0
        out[todo[ok]] = (Lc[ok] @ z[todo[ok]])[..., 0]
        todo = todo[~ok]
        if len(todo) == 0:
            break
    keep = ~torch.isnan(out).any(-1)
    return out[keep].float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200_000)
    ap.add_argument("--length", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--shard", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.threads:
        torch.set_num_threads(a.threads)
    shard = len(list(a.out.glob("gp_*.pt")))  # resume after existing shards
    done = shard * a.shard
    g = torch.Generator().manual_seed(a.seed * 100_000 + shard)
    buf = []
    while done < a.n:
        x = sample_gp(a.batch, a.length, g, a.device)
        buf.append(x.half())
        done += x.shape[0]
        if sum(b.shape[0] for b in buf) >= a.shard or done >= a.n:
            torch.save(torch.cat(buf), a.out / f"gp_{shard:04d}.pt")
            buf, shard = [], shard + 1
            print(f"{done}/{a.n}")


if __name__ == "__main__":
    main()


class GPPool:
    """Read side of the pool: memory-mapped fp16 shards, shared by all DataLoader workers via the page cache."""

    def __init__(self, path):
        files = sorted(Path(path).glob("gp_*.pt"))
        if not files:
            raise FileNotFoundError(f"no GP shards in {path}")
        self.shards = [torch.load(f, mmap=True, weights_only=True) for f in files]
        self.sizes = torch.tensor([s.shape[0] for s in self.shards])
        self.length = self.shards[0].shape[1]

    def __len__(self):
        return int(self.sizes.sum())

    def sample(self, n: int, L: int, g: torch.Generator) -> torch.Tensor:
        """n random crops of length L (L <= pool length), standardized, float32."""
        out = torch.empty(n, L)
        shard = torch.multinomial(self.sizes.float(), n, replacement=True, generator=g)
        for i in range(n):
            s = self.shards[int(shard[i])]
            row = int(torch.randint(0, s.shape[0], (1,), generator=g))
            start = int(torch.randint(0, self.length - L + 1, (1,), generator=g))
            out[i] = s[row, start : start + L].float()
        return (out - out.mean(-1, keepdim=True)) / out.std(-1, keepdim=True).clamp_min(1e-6)
