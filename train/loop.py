"""Training loop: fp32 (or fp16 autocast + GradScaler if train.amp), gradient accumulation, cosine schedule, time-based
checkpoints with resume, TensorBoard logging (loss, tokens/s, loss scale, NaN steps, GPU stats).

    uv run python -m train.loop configs/pilot.yaml train.steps=2000
"""

import argparse
import json
import math
import time

import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from model.tsfm import build_model
from priors.dataset import PriorBatches
from train.config import load_config, runs_dir
from train.gpustats import GPUStats
from train.schedule import lr_at


def make_optimizer(model, tc):
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": tc["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=tc["lr"], betas=tuple(tc["betas"]))


def train(cfg: dict):
    tc = cfg["train"]
    device = torch.device(cfg["device"] if torch.cuda.is_available() or cfg["device"] == "cpu" else "cpu")
    torch.manual_seed(cfg["seed"])
    out = runs_dir() / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    model = build_model(cfg["model"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{cfg['name']}: {n_params / 1e6:.2f}M parameters on {device}")
    opt = make_optimizer(model, tc)
    use_amp = tc["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    step, tokens = 0, 0

    ckpt_path = out / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step, tokens = ck["step"], ck["tokens"]
        print(f"resumed from step {step}")

    fwd = torch.compile(model.loss) if tc["compile"] else model.loss
    data = PriorBatches(cfg["prior"], cfg["model"]["patch"], seed=cfg["seed"] + step)  # new stream after resume
    loader = DataLoader(data, batch_size=None, num_workers=tc["num_workers"], pin_memory=device.type == "cuda",
                        persistent_workers=tc["num_workers"] > 0, prefetch_factor=4 if tc["num_workers"] else None)
    it = iter(loader)
    writer = SummaryWriter(out / "tb")
    gpu = GPUStats() if device.type == "cuda" else None

    def save():
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "step": step, "tokens": tokens, "cfg": cfg}, ckpt_path.with_suffix(".tmp"))
        ckpt_path.with_suffix(".tmp").replace(ckpt_path)

    def snapshot():  # kept copies, for rollback after a blow-up and checkpoint choice on validation years
        import shutil
        shutil.copyfile(ckpt_path, out / f"step_{step:07d}.pt")

    P = cfg["model"]["patch"]
    t_log, t_ckpt, tok_log, wait_data, nan_steps = time.time(), time.time(), 0, 0.0, 0
    t_snap, t_start, step_start = time.time(), time.time(), step
    model.train()
    while step < tc["steps"]:
        lr = lr_at(step, tc["lr"], tc["warmup"], tc["steps"], tc["min_lr_frac"])
        for gr in opt.param_groups:
            gr["lr"] = lr
        loss_acc = 0.0
        for _ in range(tc["accum"]):
            t0 = time.time()
            x, roles = next(it)
            wait_data += time.time() - t0
            x, roles = x.to(device, non_blocking=True), roles.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                loss = fwd(x, roles) / tc["accum"]
            scaler.scale(loss).backward()
            loss_acc += loss.item()
            ntok = x.shape[0] * x.shape[1] * x.shape[2] // P
            tokens += ntok
            tok_log += ntok
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        finite = math.isfinite(loss_acc) and bool(torch.isfinite(gnorm))
        if not finite:
            nan_steps += 1
        if use_amp:
            scaler.step(opt)  # skips the step on inf/nan grads
            scaler.update()
        elif finite:  # fp32: no scaler, so skip non-finite steps ourselves (one bad batch must not poison Adam state)
            opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % tc["log_every"] == 0:
            dt = time.time() - t_log
            logs = {"loss": loss_acc, "lr": lr, "grad_norm": float(gnorm), "tokens_per_s": tok_log / dt,
                    "loss_scale": scaler.get_scale() if use_amp else 1.0, "nan_steps": nan_steps,
                    "data_wait_frac": wait_data / dt, "tokens": tokens,
                    "eta_hours": (tc["steps"] - step) * (time.time() - t_start) / max(1, step - step_start) / 3600}
            if device.type == "cuda":
                logs["gpu/mem_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
                logs.update(gpu.read())
            for k, v in logs.items():
                writer.add_scalar(k, v, step)
            print(f"step {step} " + " ".join(f"{k}={v:.4g}" for k, v in logs.items()), flush=True)
            t_log, tok_log, wait_data = time.time(), 0, 0.0
        if time.time() - t_ckpt > tc["ckpt_minutes"] * 60:
            save()
            t_ckpt = time.time()
            if tc.get("snapshot_hours") and time.time() - t_snap > tc["snapshot_hours"] * 3600:
                snapshot()
                t_snap = time.time()
    save()
    snapshot()
    writer.close()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*", help="a.b=value")
    a = ap.parse_args()
    train(load_config(a.config, a.overrides))


if __name__ == "__main__":
    main()
