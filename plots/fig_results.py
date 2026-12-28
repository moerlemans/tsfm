"""Blog figures from results/blog/*.csv (run plots.blog_numbers first).

    PYTHONPATH=. python -m plots.fig_results

  blog/figures/ours_by_task.png   our model vs Timestral-5M, the best big TSFM and LightGBM: MAE per task T1-T4,
                                  one panel per lead bucket (test 2024-25, every 8th day)
  blog/figures/context.png        context-window benchmark on T4: MAE against context length
"""

from pathlib import Path

import numpy as np
import pandas as pd

from plots.style import COLOR, GREY, LABEL, TEXT_2, setup

R = Path("results/blog")
OUT = Path("blog/figures")
BUCKETS = ["1-6 h", "7-24 h", "25-48 h"]
TASK_LABEL = {"T1": "T1\ntemperature\nonly", "T2": "T2\n+ calendar\n& sun", "T3": "T3\n+ local\nweather", "T4": "T4\n+ neighbour\nstations"}


def ours_by_task(plt):
    d = pd.read_csv(R / "ours_by_task.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), sharey=False)
    tasks = ["T1", "T2", "T3", "T4"]
    x = np.arange(4)
    for ax, b in zip(axes, BUCKETS):
        for m in ["lightgbm", "timestral-209M", "timestral-5M", "ours-5M"]:
            s = d[(d.model == m) & (d.bucket == b)].set_index("task").reindex(tasks)
            ls = "--" if m == "lightgbm" else "-"
            ax.plot(x, s.mae, ls, color=COLOR[m], marker="o", ms=5, lw=1.8 if m == "lightgbm" else 2)
        ax.set_title(f"lead {b}", loc="left", fontsize=10, color=TEXT_2)
        ax.set_xticks(x, [TASK_LABEL[t] for t in tasks], fontsize=7.5)
        ax.set_xlim(-0.3, 3.3)
        ax.set_ylabel("mean absolute error (°C)" if b == BUCKETS[0] else "")
    handles = [plt.Line2D([], [], color=COLOR[m], ls="--" if m == "lightgbm" else "-", marker="o", ms=5)
               for m in ["ours-5M", "timestral-5M", "timestral-209M", "lightgbm"]]
    fig.legend(handles, [LABEL[m] for m in ["ours-5M", "timestral-5M", "timestral-209M", "lightgbm"]],
               loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), fontsize=9)
    fig.suptitle("More information in the input: who uses it? (test years 2024–25, lower is better; y-axes differ per panel)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "ours_by_task.png")
    plt.close(fig)


def context(plt):
    d = pd.read_csv(R / "context.csv")
    ref = d[d.family == "lightgbm"].set_index("bucket").mae
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, b in zip(axes, ["1-6 h", "25-48 h"]):
        ax.axhline(ref[b], color=GREY, ls="--", lw=1.5)
        ax.text(150, ref[b], " LightGBM, 17 years of history", va="bottom", fontsize=8, color=TEXT_2)
        ends = []
        for fam in ["chronos-2", "ours", "lgbm-window"]:
            s = d[(d.family == fam) & (d.bucket == b)].sort_values("context_h")
            if s.empty:
                continue
            ax.plot(s.context_h, s.mae, color=COLOR[fam], marker="o", ms=5)
            ends.append([s.mae.iloc[-1], fam, s.context_h.iloc[-1]])
        lo = min(ref[b], d[d.bucket == b].mae.min())
        hi = d[d.bucket == b].mae.max()
        rng = hi - lo
        ax.set_ylim(lo - 0.06 * rng, hi + 0.2 * rng)
        ends.sort()
        for i in range(1, len(ends)):  # keep end labels apart
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.13 * rng)
        short = {"chronos-2": "Chronos-2", "ours": "Ours (5M)", "lgbm-window": "LightGBM,\nwindow only"}
        for y, fam, x in ends:
            ax.text(x * 1.12, y, short[fam], va="center", fontsize=8, color=TEXT_2)
        ax.axvspan(2600, 9500, color="#f4f4f4", zorder=0)
        ax.text(2750, hi + 0.19 * rng, "longer than our\ntraining windows", va="top", fontsize=7, color=TEXT_2)
        ax.set_xscale("log")
        ticks = [168, 512, 1024, 2048, 8192]
        ax.set_xticks(ticks, ["1 wk", "3 wk", "6 wk", "12 wk", "~1 yr"], fontsize=8)
        ax.minorticks_off()
        ax.set_xlim(140, 9500)
        ax.set_title(f"lead {b}", loc="left", fontsize=10, color=TEXT_2)
        ax.set_ylabel("mean absolute error (°C)" if b == "1-6 h" else "")
        ax.set_xlabel("context: how much history the model sees (log scale)")
    fig.suptitle("Same window for every model (T4, test years 2024–25, lower is better; y-axes differ per panel)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "context.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt = setup()
    ours_by_task(plt)
    context(plt)
    print("->", OUT)


if __name__ == "__main__":
    main()
