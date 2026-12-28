"""Figures for the "training our own model" section.

    PYTHONPATH=. python -m plots.fig_training

  blog/figures/synthetic.png   what the model trains on: synthetic series from the prior next to one real KNMI series
  blog/figures/covariates.png  the covariate story: how much a perfectly informative covariate helps, per model version
                               (synthetic probe, scripts/cov_probe.py; numbers from $TSFM_RUNS/logs/*probe*.log)
"""

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_knmi.load import KNMI
from plots.style import BLUE, GREY, ORANGE, TEXT_2, setup
from priors.univariate import sample_univariate, weather_like
from train.config import runs_dir

OUT = Path("blog/figures")


def synthetic(plt):
    """Hand-picked draws (seeds chosen for visible structure; many draws are noisier), 3 weeks each."""
    L = 24 * 21
    panels = []
    for seed in (30, 21, 9):
        panels.append(("synthetic: generic", sample_univariate(1, L, torch.Generator().manual_seed(seed))[0].numpy(), None))
    for seed in (34, 26):
        panels.append(("synthetic: weather-shaped", weather_like(1, L, torch.Generator().manual_seed(seed))[0].numpy(), None))
    panels.append(("synthetic: generic", sample_univariate(1, L, torch.Generator().manual_seed(22))[0].numpy(), None))
    d = KNMI()
    p = d.pos(pd.Timestamp("2024-04-02 00:00", tz="UTC"))
    panels.append(("real: De Bilt, April 2024", d.values[260]["T"][p : p + L], None))
    order = [0, 3, 1, 5, 6, 4, 2]
    fig, axes = plt.subplots(2, 4, figsize=(12, 4.6))
    axes = axes.ravel()
    for ax, k in zip(axes, order):
        title, y, cov = panels[k]
        real = title.startswith("real")
        ax.plot(y, color=ORANGE if real else BLUE, lw=1.3)
        if cov is not None:
            ax2 = ax.twinx()  # covariate on its own (hidden) scale: shape only
            ax2.plot(cov[0], color=GREY, lw=1)
            ax2.set_yticks([]); ax2.spines[:].set_visible(False); ax2.grid(False)
        ax.set_title(title, loc="left", fontsize=8.5, color=TEXT_2)
        ax.set_xticks([0, 168, 336, 504], ["0", "1 wk", "2 wk", "3 wk"], fontsize=7)
        ax.set_yticks([])
    axes[-1].axis("off")
    axes[-1].text(0.02, 0.5, "Every panel: 3 weeks of hourly values.\n\nDuring training every series is drawn\n"
                  "fresh: ~90 billion values in total,\nno real data. Examples picked to\nshow structure; many draws are noisier.",
                  fontsize=8.5, color=TEXT_2, va="center")
    fig.suptitle("What the model learns from: synthetic series (blue) and, for comparison, real temperature (orange)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "synthetic.png")
    plt.close(fig)


def covariates(plt):
    logs = runs_dir() / "logs"
    runs = [("Pilot 2\n(periodic synthetic\ncovariates only)", "pilot2.probe.log"),
            ("Pilot 3b\n(fixed synthetic\ndata)", "pilot3b.probe.log"), ("Final model\n(5M, 38 h)", "main.probe_67903.log")]
    gains = []
    for _, f in runs:
        txt = (logs / f).read_text()
        line = [l for l in txt.splitlines() if l.startswith("FUTURE lag 0")][0]
        r = ast.literal_eval(re.search(r"\{.*\}", line).group(0))
        gains.append(100 * (1 - r["real"] / r["shuf"]))
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    x = np.arange(len(runs))
    ax.bar(x, gains, color=[GREY, GREY, BLUE], width=0.55)
    for xi, v in zip(x, gains):
        ax.text(xi, v + 0.4, f"{v:.0f}%", ha="center", fontsize=9)
    ax.set_xticks(x, [r[0] for r in runs], fontsize=8)
    ax.set_xlim(-0.5, 3.6)
    ax.set_ylabel("error reduction from the\ncovariate (%)")
    ax.text(2.45, gains[-1] * 0.55, "On real weather (T1 -> T4,\n1-2 days ahead) the final\nmodel gains nothing:\n"
            "+1.5% error, vs -9.5% for\nLightGBM and -2 to -4%\nfor the best big TSFMs.", fontsize=8.5, color=TEXT_2, va="center")
    ax.set_title("Synthetic test: the target is a copy of a known-future covariate. Does the model read it?",
                 loc="left", fontsize=10)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "covariates.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt = setup()
    synthetic(plt)
    covariates(plt)
    print("->", OUT)


if __name__ == "__main__":
    main()
