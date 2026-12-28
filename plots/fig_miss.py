"""Where everybody fails: the forecast moment with the largest average error over all models on T4 (test years),
2025-02-20 00 UTC (picked by plots/blog_numbers-style search: highest mean 48 h MAE across LightGBM,
Timestral-209M, Chronos-2 and ours, at every station).

    PYTHONPATH=. python -m plots.fig_miss [--station 260]
-> blog/figures/miss.png
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data_knmi.load import KNMI
from plots.style import COLOR, LABEL, TEXT, TEXT_2, setup
from train.config import runs_dir

ORIGIN = pd.Timestamp("2025-02-20 00:00", tz="UTC")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", type=int, default=260)
    a = ap.parse_args()
    plt = setup()
    d = KNMI()
    p = d.pos(ORIGIN)
    hist = np.arange(-24 * 5, 49)
    T = d.values[a.station]["T"][p + hist[0] : p + hist[-1] + 1]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(hist[hist <= 0], T[hist <= 0], color=TEXT, lw=1.6)
    ax.plot(hist[hist >= 0], T[hist >= 0], color=TEXT, lw=1.6, ls=(0, (2, 2)))
    ax.text(48, T[-1], " what happened", color=TEXT, fontsize=8, va="center")
    for m in ["lightgbm", "timestral-209M"]:
        f = pd.read_parquet(runs_dir() / "forecasts" / f"{m}__T4__2024-2025.parquet",
                            filters=[("station", "==", a.station)], columns=["origin", "lead", "q10", "q50", "q90"])
        f = f[f.origin == ORIGIN].sort_values("lead")
        ax.fill_between(f.lead, f.q10, f.q90, color=COLOR[m], alpha=0.12, lw=0)
        ax.plot(f.lead, f.q50, color=COLOR[m], lw=2)
        ax.text(48, f.q50.iloc[-1], f" {LABEL[m]}", color=COLOR[m], fontsize=8, va="center")
    ax.axvline(0, color=TEXT, lw=1)
    ax.text(0, ax.get_ylim()[1], " forecast made here", fontsize=8, va="top", color=TEXT_2)
    ax.set_xlim(hist[0], 48)
    ax.set_xlabel("hours relative to the forecast moment (20 Feb 2025, 01:00 Dutch time)")
    ax.set_ylabel("temperature (°C)")
    ax.set_title("The forecast moment with the largest average miss: De Bilt, 20 February 2025 (median and 80% band)",
                 loc="left", fontsize=10)
    out = Path("blog/figures/miss.png")
    fig.tight_layout()
    fig.savefig(out)
    print("->", out)


if __name__ == "__main__":
    main()
