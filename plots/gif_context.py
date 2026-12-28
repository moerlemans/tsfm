"""Explainer GIF for the context section: what each model sees, then the same window for everyone.

    PYTHONPATH=. python -m plots.gif_context
reads results/blog/context.csv (written by plots.blog_numbers) -> blog/figures/context.gif
Contexts missing from context.csv (e.g. per-window LightGBM not finished) are shown as "running".
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from plots.style import BLUE, COLOR, GREY, ORANGE, TEXT, TEXT_2, setup

W, HGT, DPI = 9, 5.0, 100
CTX = [168, 512, 1024, 2048, 8192]
CTX_LABEL = {168: "1 week", 512: "3 weeks", 1024: "6 weeks", 2048: "12 weeks", 8192: "~1 year"}
FAM = [("chronos-2", "Chronos-2 (big TSFM)"), ("ours", "Ours (5M TSFM)"), ("lgbm-window", "LightGBM, window only")]
BUCKET = "25-48 h"


def grab(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def main():
    plt = setup()
    d = pd.read_csv("results/blog/context.csv")
    d = d[d.bucket == BUCKET]
    ref = float(d[d.family == "lightgbm"].mae.iloc[0])
    mae = {(r.family, int(r.context_h)): r.mae for r in d.dropna(subset=["context_h"]).itertuples()}
    frames = []

    # ---- scene 1: what each model sees in the main benchmark
    fig = plt.figure(figsize=(W, HGT), dpi=DPI)
    for step in (1, 2, 3):
        fig.clf()
        fig.text(0.02, 0.93, "What each model sees in the main benchmark", fontsize=14, weight="bold")
        fig.text(0.02, 0.87, "LightGBM learns from 17 years of history. A time series foundation model only reads "
                             "the window in its context.", fontsize=10, color=TEXT_2)
        ax = fig.add_axes([0.06, 0.2, 0.9, 0.55])
        ax.set_xlim(2004.5, 2026), ax.set_ylim(-0.5, 2.3)
        ax.set_yticks([]), ax.grid(axis="y", visible=False)
        for s in ("left",):
            ax.spines[s].set_visible(False)
        ax.set_xticks(range(2005, 2026, 4))
        now = 2024.45
        ax.axvline(now, color=TEXT, lw=1)
        ax.text(now, 2.2, "a forecast\nmoment (2024)", fontsize=9, ha="center", va="top",
                bbox=dict(fc="white", ec="none", pad=1))
        ax.axvspan(2024, 2026, color="#f4f4f4", zorder=0)
        ax.text(2025, -0.4, "test years", ha="center", fontsize=8, color=TEXT_2)
        if step >= 1:
            ax.barh(1.2, 2022 - 2005, left=2005, height=0.45, color=GREY, alpha=0.85)
            ax.text(2005.2, 1.55, "LightGBM: trained on 2005–2021 (17 years, every hour)", fontsize=10, color=TEXT)
        if step >= 2:
            w = 1024 / (24 * 365.25)
            ax.barh(0.3, w, left=now - w, height=0.45, color=ORANGE)
            ax.annotate("time series foundation model: the last 6 weeks (1024 h)", (now - w, 0.3), xytext=(2012.5, 0.3),
                        fontsize=10, va="center", color=TEXT,
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.4))
        if step >= 3:
            fig.text(0.5, 0.05, "Is LightGBM better because of the model, or because of the data? "
                                "Give everyone the same window.", ha="center", fontsize=11, color=TEXT)
        frames.append((grab(fig), [1800, 2500, 5000][step - 1]))
    plt.close(fig)

    # ---- scene 2: the same window for everyone, growing
    fig = plt.figure(figsize=(W, HGT), dpi=DPI)
    for k in range(len(CTX)):
        for phase in ("bars", "points"):
            fig.clf()
            C = CTX[k]
            fig.text(0.02, 0.93, f"Same window for everyone: the last {CTX_LABEL[C]} ({C} h)", fontsize=14,
                     weight="bold")
            fig.text(0.02, 0.87, "Every model gets exactly this history (with all covariates) and forecasts the next "
                                 "48 hours.", fontsize=10, color=TEXT_2)
            # left: the windows
            axl = fig.add_axes([0.05, 0.16, 0.38, 0.6])
            axl.set_xscale("log"), axl.set_xlim(9000, 120), axl.set_ylim(-0.6, 2.6)
            axl.set_yticks([]), axl.grid(axis="y", visible=False), axl.spines["left"].set_visible(False)
            axl.set_xticks(CTX, [CTX_LABEL[c] for c in CTX], fontsize=7.5, rotation=30)
            axl.minorticks_off()
            axl.set_xlabel("hours of history before 'now' (log scale)", fontsize=8.5)
            for i, (fam, lab) in enumerate(FAM):
                y = 2 - i
                axl.barh(y, C - 100, left=100, height=0.5, color=COLOR[fam], alpha=0.85)
                axl.text(9000, y + 0.38, lab, fontsize=9, color=TEXT)
            if C > 2048:
                axl.text(9000, 0.62, "(trained on at most 2048 h)", fontsize=8, color=BLUE, va="bottom")
            # right: error so far
            axr = fig.add_axes([0.55, 0.16, 0.42, 0.6])
            axr.set_xscale("log"), axr.set_xlim(140, 10000), axr.set_ylim(2.2, 3.6)
            axr.set_xticks(CTX, [CTX_LABEL[c] for c in CTX], fontsize=7.5, rotation=30)
            axr.minorticks_off()
            axr.set_ylabel("average miss 1–2 days ahead (°C)", fontsize=9)
            axr.axhline(ref, color=GREY, ls="--", lw=1.4)
            axr.text(150, ref - 0.02, "LightGBM, 17 years of history", fontsize=8, color=TEXT_2, va="top")
            upto = CTX[: k + (1 if phase == "points" else 0)]
            for fam, lab in FAM:
                xs = [c for c in upto if (fam, c) in mae]
                if xs:
                    axr.plot(xs, [mae[(fam, c)] for c in xs], color=COLOR[fam], marker="o", ms=6, lw=2)
                if phase == "points":
                    if (fam, C) in mae:
                        axr.annotate(f"{mae[(fam, C)]:.1f}", (C, mae[(fam, C)]), xytext=(7, {"chronos-2": -6, "lgbm-window": 6}.get(fam, 0)),
                                     textcoords="offset points", fontsize=9, va="center", color=COLOR[fam],
                                     weight="bold")
                    else:
                        axr.text(C * 0.93, 3.0, "window LightGBM:\nstill running", fontsize=8, color=COLOR[fam], ha="right",
                                 va="top")
            last = k == len(CTX) - 1 and phase == "points"
            frames.append((grab(fig), 1200 if phase == "bars" else (7000 if last else 2600)))
    plt.close(fig)

    out = Path("blog/figures/context.gif")
    imgs = [f for f, _ in frames]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=[t for _, t in frames], loop=0, optimize=True)
    print("->", out, len(frames), "frames,", sum(t for _, t in frames) / 1000, "s")


if __name__ == "__main__":
    main()
