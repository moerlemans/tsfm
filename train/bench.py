"""Microbenchmarks used to size the main run (batch, precision, number of steps).

    uv run python -m train.bench model configs/main.yaml       # GPU: tokens/s + peak memory vs batch/length, compile on/off
    uv run python -m train.bench prior configs/main.yaml       # CPU: generator throughput (tokens/s per worker)
    uv run python -m train.bench env                           # GPU name, capability, bf16, SDPA backends
"""

import argparse
import time

import torch

from model.tsfm import build_model
from priors.dataset import PriorBatches
from train.config import load_config


def bench_env():
    print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(p.name, f"cc {p.major}.{p.minor}", f"{p.total_memory / 2**30:.1f} GB", "bf16:", torch.cuda.is_bf16_supported())
        from torch.backends.cuda import flash_sdp_enabled, math_sdp_enabled, mem_efficient_sdp_enabled
        print("sdp flash/mem_eff/math enabled:", flash_sdp_enabled(), mem_efficient_sdp_enabled(), math_sdp_enabled())


def bench_prior(cfg, seconds: float):
    ds = PriorBatches(cfg["prior"], cfg["model"]["patch"], seed=0)
    it = iter(ds)
    tok, n, t0 = 0, 0, time.time()
    while time.time() - t0 < seconds:
        x, r = next(it)
        tok += x.shape[0] * x.shape[1] * x.shape[2] // cfg["model"]["patch"]
        n += 1
    dt = time.time() - t0
    print(f"prior phase {cfg['prior']['phase']}: {tok / dt:,.0f} tokens/s per worker ({n / dt:.2f} batches/s)")


def bench_model(cfg, steps: int, compile_: bool):
    dev = torch.device("cuda")
    model = build_model(cfg["model"]).to(dev)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params, compile={compile_}")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    fwd = torch.compile(model.loss, dynamic=True) if compile_ else model.loss
    P = cfg["model"]["patch"]
    for C, L in [(1, 1024), (1, 2048), (8, 1024), (16, 2048)]:
        for tokens in [8192, 16384, 32768]:
            B = max(1, tokens // (C * L // P))
            x = torch.randn(B, C, L, device=dev).cumsum(-1)
            roles = torch.ones(B, C, dtype=torch.long, device=dev)
            if C > 1:
                roles[:, C // 2 :] = 3
            torch.cuda.reset_peak_memory_stats()
            try:
                for i in range(steps + 3):
                    if i == 3:
                        torch.cuda.synchronize()
                        t0 = time.time()
                    with torch.autocast("cuda", dtype=torch.float16):
                        loss = fwd(x, roles)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                dt = (time.time() - t0) / steps
                mem = torch.cuda.max_memory_allocated() / 2**20
                print(f"C={C:2d} L={L} tokens={B * C * L // P:6d}: {B * C * L // P / dt:9,.0f} tok/s  peak {mem:6.0f} MB")
            except torch.cuda.OutOfMemoryError:
                print(f"C={C:2d} L={L} tokens={tokens}: OOM")
                torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["env", "model", "prior"])
    ap.add_argument("config", nargs="?", default="configs/main.yaml")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    if a.what == "env":
        return bench_env()
    cfg = load_config(a.config)
    if a.what == "prior":
        torch.set_num_threads(1)
        bench_prior(cfg, a.seconds)
    else:
        bench_model(cfg, a.steps, a.compile)


if __name__ == "__main__":
    main()
