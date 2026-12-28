"""Explainer GIF for section 1: what a forecasting problem is, and the two ways to solve it.

    PYTHONPATH=. python -m plots.gif_timeseries [--start 2024-06-12T00]

Real data (KNMI De Bilt) and real forecasts from the benchmark (temperature-only files, test years).
Scenes, joined by slide transitions:
  1. the goal: "now" moves through a temperature series; the next 48 hours are to be predicted
  2. diagram: method 1, a classical model (fit on x_train, y_train; predict x_test; evaluate)
  3. diagram: method 2, a time series foundation model (x_context, y_context, x_test -> forecast, no fitting)
  4. diagram: side by side, one function f(x_train, y_train, x_test) -> y_hat
  5. method 1 on the data: LightGBM, trained on earlier years, input = the last 24 h + the sun ahead
  6. method 2 on the data: the TSFM reads its context (the recent weeks) + the sun ahead
  7. time rolls on: both forecast again at every 00 and 12 UTC
-> blog/figures/timeseries.gif
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

from data_knmi.load import KNMI
from plots.overview import diagrams as overview_diagrams
from plots.style import AQUA, GREY, GREY_LIGHT, ORANGE, TEXT, TEXT_2, setup
from train.config import runs_dir

STN, H = 260, 48
PAST_SHOW, FUT_SHOW = 96, 56  # visible window around "now" (hours)
W, HGT, DPI = 9, 5.6, 80
TITLE_FS, SUB_FS = 17, 11
TSFM_NAME = "time series foundation model"


def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def grab(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


def slide(a, b, n=8, ms=70):
    """b pushes a out to the left."""
    w = a.width
    out = []
    for t in ease(np.linspace(0, 1, n + 2)[1:-1]):
        c = Image.new("RGB", a.size, "white")
        dx = int(round(t * w))
        c.paste(a, (-dx, 0))
        c.paste(b, (w - dx, 0))
        out.append((c, ms))
    return out


def load_fc(name, origins):
    f = runs_dir() / "forecasts" / f"{name}__T1__2024-2025.parquet"
    d = pd.read_parquet(f, filters=[("station", "==", STN)], columns=["origin", "lead", "q10", "q50", "q90"])
    return {o: d[d.origin == o].sort_values("lead") for o in origins}


# ---------------------------------------------------------------- diagrams
def box(ax, x, y, w, h, text, color, alpha=1.0, fs=15, dx=0.0):
    x = x + dx
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=color, ec="none",
                                alpha=0.15 * alpha))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc="none", ec=color,
                                lw=1.8, alpha=alpha))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold", color=TEXT, alpha=alpha)


def arrow(ax, p, q, alpha=1.0, dx=0.0):
    ax.add_patch(FancyArrowPatch((p[0] + dx, p[1]), (q[0] + dx, q[1]), arrowstyle="-|>", mutation_scale=16,
                                 color=TEXT_2, lw=1.8, alpha=alpha))


def note(ax, x, y, s, alpha=1.0, dx=0.0, **kw):
    kw = {"ha": "center", "fontsize": 11, "color": TEXT_2, **kw}
    ax.text(x + dx, y, s, alpha=alpha, **kw)


def build_scene(fig, title, sub, elements, frames_per=7, ms=65, hold=3500, side=None):
    """Elements appear one after another, sliding in from the left (or per-element side) and fading in."""
    out = []
    side = side or [-1] * len(elements)

    def draw(progress):
        fig.clf()
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
        ax.text(0.03, 0.9, title, fontsize=TITLE_FS + 1, weight="bold", color=TEXT)
        ax.text(0.03, 0.84, sub, fontsize=SUB_FS + (5 if "$" in sub else 0), color=TEXT_2 if "$" not in sub else TEXT,
                va="top")
        for el, p, sd in zip(elements, progress, side):
            if p > 0:
                e = ease(p)
                el(ax, e, sd * 0.12 * (1 - e))
        return grab(fig)

    n = len(elements)
    for i in range(n):
        for k in range(1, frames_per + 1):
            prog = [1.0] * i + [k / frames_per] + [0.0] * (n - i - 1)
            out.append((draw(prog), ms))
        out[-1] = (out[-1][0], 550)
    out[-1] = (out[-1][0], hold)
    return out


def diagrams(plt):
    fig = plt.figure(figsize=(W, HGT), dpi=DPI)
    scenes = []
    B, O = GREY, ORANGE
    classical = [
        lambda ax, a, dx: box(ax, 0.04, 0.52, 0.2, 0.15, "$x_{train},\\ y_{train}$", B, a, dx=dx),
        lambda ax, a, dx: (arrow(ax, (0.245, 0.595), (0.315, 0.595), a, dx),
                           box(ax, 0.32, 0.52, 0.2, 0.15, "fit  $\\hat\\theta$", B, a, dx=dx)),
        lambda ax, a, dx: (box(ax, 0.04, 0.22, 0.2, 0.15, "$x_{test}$", B, a, dx=dx),
                           arrow(ax, (0.42, 0.515), (0.42, 0.375), a, dx),
                           arrow(ax, (0.245, 0.295), (0.315, 0.295), a, dx),
                           box(ax, 0.32, 0.22, 0.2, 0.15, "$f_{\\hat\\theta}$", B, a, fs=18, dx=dx)),
        lambda ax, a, dx: (arrow(ax, (0.525, 0.295), (0.595, 0.295), a, dx),
                           box(ax, 0.6, 0.22, 0.13, 0.15, "$\\hat y_{test}$", B, a, dx=dx)),
        lambda ax, a, dx: (arrow(ax, (0.735, 0.295), (0.785, 0.295), a, dx),
                           box(ax, 0.79, 0.22, 0.17, 0.15, "$\\hat y_{test}$ vs $y_{test}$", GREY, a, fs=12, dx=dx),
                           note(ax, 0.875, 0.16, "evaluate", a, dx)),
    ]
    scenes.append(build_scene(fig, "Method 1: fit a model on your history",
                              "e.g. ARIMA, VAR, LightGBM", classical))
    tsfm = [
        lambda ax, a, dx: box(ax, 0.04, 0.52, 0.24, 0.15, "$x_{context},\\ y_{context}$", O, a, dx=dx),
        lambda ax, a, dx: box(ax, 0.04, 0.22, 0.24, 0.15, "$x_{test}$", O, a, dx=dx),
        lambda ax, a, dx: (arrow(ax, (0.285, 0.595), (0.375, 0.5), a, dx),
                           arrow(ax, (0.285, 0.295), (0.375, 0.39), a, dx),
                           box(ax, 0.38, 0.33, 0.22, 0.22, "TSFM", O, a, fs=18, dx=dx),
                           note(ax, 0.49, 0.27, "pretrained on millions\nof other series, frozen", a, dx, va="top",
                                fontsize=10)),
        lambda ax, a, dx: (arrow(ax, (0.605, 0.44), (0.695, 0.44), a, dx),
                           box(ax, 0.7, 0.365, 0.16, 0.15, "$\\hat y_{test}$", O, a, dx=dx)),
        lambda ax, a, dx: note(ax, 0.5, 0.08, "no fitting on your data", a, dx, fontsize=14, color=TEXT,
                               weight="bold"),
    ]
    scenes.append(build_scene(fig, f"Method 2: ask a pretrained {TSFM_NAME}",
                              "e.g. Chronos-2, TimesFM, Timestral", tsfm))

    def left(ax, a, dx):
        note(ax, 0.25 + dx, 0.7, "classical", a, fontsize=13, color=B, weight="bold")
        box(ax, 0.02, 0.45, 0.16, 0.13, "$x_{train}, y_{train}$", B, a, fs=12, dx=dx)
        arrow(ax, (0.185, 0.515), (0.225, 0.515), a, dx)
        box(ax, 0.23, 0.45, 0.09, 0.13, "fit", B, a, fs=12, dx=dx)
        box(ax, 0.02, 0.2, 0.16, 0.13, "$x_{test}$", B, a, fs=12, dx=dx)
        arrow(ax, (0.275, 0.445), (0.275, 0.335), a, dx)
        arrow(ax, (0.185, 0.265), (0.225, 0.265), a, dx)
        box(ax, 0.23, 0.2, 0.09, 0.13, "$f_{\\hat\\theta}$", B, a, fs=14, dx=dx)
        arrow(ax, (0.325, 0.265), (0.365, 0.265), a, dx)
        box(ax, 0.37, 0.2, 0.1, 0.13, "$\\hat y_{test}$", B, a, fs=13, dx=dx)
        note(ax, 0.25 + dx, 0.08, "train data: used to fit", a, color=TEXT)

    def right(ax, a, dx):
        note(ax, 0.75 + dx, 0.7, TSFM_NAME, a, fontsize=13, color=O, weight="bold")
        box(ax, 0.53, 0.45, 0.16, 0.13, "$x_{train}, y_{train}$", O, a, fs=12, dx=dx)
        box(ax, 0.53, 0.2, 0.16, 0.13, "$x_{test}$", O, a, fs=12, dx=dx)
        arrow(ax, (0.695, 0.515), (0.735, 0.44), a, dx)
        arrow(ax, (0.695, 0.265), (0.735, 0.34), a, dx)
        box(ax, 0.74, 0.28, 0.1, 0.2, "TSFM", O, a, fs=13, dx=dx)
        arrow(ax, (0.845, 0.38), (0.875, 0.38), a, dx)
        box(ax, 0.88, 0.315, 0.1, 0.13, "$\\hat y_{test}$", O, a, fs=13, dx=dx)
        note(ax, 0.75 + dx, 0.08, "train data: just input", a, color=TEXT)

    def divider(ax, a, dx):
        ax.plot([0.5, 0.5], [0.05, 0.76], color=GREY_LIGHT, lw=1, alpha=a)

    scenes.append(build_scene(fig, "Two methods, one function",
                              "$f(x_{train},\\ y_{train},\\ x_{test}) \\rightarrow \\hat y_{test}$",
                              [divider, left, right], frames_per=10, hold=6500, side=[0, -1, 1]))
    plt.close(fig)
    return scenes


# ---------------------------------------------------------------- data scenes
class Data:
    def __init__(self, plt, start):
        d = self.d = KNMI()
        now0 = pd.Timestamp(start, tz="UTC")
        self.nows = [now0 + pd.Timedelta(hours=12 * k) for k in range(8)]
        self.p0 = p0 = d.pos(now0)
        lo, hi = p0 - 24 * 9, p0 + 24 * 7
        self.hours = np.arange(lo, hi) - p0
        self.T = d.values[STN]["T"][lo:hi]
        self.TD = d.values[STN]["TD"][lo:hi]
        self.sun = d.future[STN][d.future_names.index("sun_elev")][lo:hi]
        self.tsfm, self.lgbm = load_fc("timestral-209M", self.nows), load_fc("lightgbm", self.nows)
        self.ylo, self.yhi = np.nanmin(self.T) - 3, np.nanmax(self.T) + 3
        self.fig, (self.ax_b, self.ax, self.ax_s, self.ax_d) = plt.subplots(
            4, 1, figsize=(W, HGT), dpi=DPI, sharex=True, gridspec_kw=dict(height_ratios=[0.75, 3, 1, 1]))
        self.fig.subplots_adjust(top=0.8, bottom=0.08, left=0.09, right=0.97, hspace=0.12)
        self.title = self.fig.text(0.015, 0.935, "", fontsize=TITLE_FS, weight="bold", color=TEXT)
        self.sub = self.fig.text(0.015, 0.895, "", fontsize=SUB_FS, color=TEXT_2, va="top")

    def base(self, now_h, question=False):
        ax, ax_s, ax_d, ax_b, hours = self.ax, self.ax_s, self.ax_d, self.ax_b, self.hours
        for a_ in (ax, ax_s, ax_d, ax_b):
            a_.clear()
        x0, x1 = now_h - PAST_SHOW, now_h + FUT_SHOW
        past = hours <= now_h
        ax.plot(hours[past], self.T[past], color=TEXT, lw=1.8)
        ax.plot(hours[~past], self.T[~past], color=GREY_LIGHT, lw=1.3, ls=(0, (2, 2)))
        ax_d.plot(hours[past], self.TD[past], color=TEXT_2, lw=1.3)
        ax_s.plot(hours, self.sun, color=AQUA, lw=1.5)
        for a_ in (ax, ax_s, ax_d):
            a_.axvline(now_h, color=TEXT, lw=1)
            a_.axvspan(now_h, x1, color="#f7f7f7", zorder=0)
        ax_b.set_xlim(x0, x1), ax_b.set_ylim(0, 1), ax_b.axis("off")
        ax.set_ylim(self.ylo, self.yhi)
        ax.text(now_h, self.yhi - 0.6, " now", fontsize=10, va="top", weight="bold")
        ax.set_ylabel("temperature\n(°C)", fontsize=9)
        ax_s.set_ylabel("sun\nheight", fontsize=9)
        ax_d.set_ylabel("dew point\n(°C)", fontsize=9)
        ax_s.text(0.995, 0.08, "known in advance", transform=ax_s.transAxes, ha="right", fontsize=8, color=TEXT_2,
                  bbox=dict(fc="white", ec="none", pad=1))
        ax_d.text(0.995, 0.08, "not known in advance", transform=ax_d.transAxes, ha="right", fontsize=8,
                  color=TEXT_2, bbox=dict(fc="white", ec="none", pad=1))
        ax_d.set_xlabel("hours", fontsize=9)
        if question:
            ax.text(now_h + H / 2, (self.ylo + self.yhi) / 2, "?", fontsize=54, color=GREY, ha="center",
                    va="center", alpha=0.6)
            self.bar(now_h, now_h + H, 0.5, GREY, "to predict: the next 48 hours")

    def bar(self, a, b, y, color, label, alpha=0.85, lab_x=None):
        self.ax_b.add_patch(Rectangle((a, y - 0.17), max(b - a, 0.01), 0.34, fc=color, ec="none", alpha=alpha))
        if label:
            self.ax_b.text(lab_x if lab_x is not None else a + 1.5, y, label, fontsize=9, color="white",
                           va="center", weight="bold", clip_on=True)

    def fan(self, fc, color, now_t, upto=H, alpha=0.18):
        f = fc[now_t]
        f = f[f.lead <= upto]
        x = (self.d.pos(now_t) - self.p0) + f.lead.to_numpy()
        self.ax.fill_between(x, f.q10, f.q90, color=color, alpha=alpha, lw=0)
        self.ax.plot(x, f.q50, color=color, lw=2.4)

    def legend(self, items):
        for k, (lab, col) in enumerate(items):
            self.ax.text(0.01, 0.06 + 0.09 * k, f"— {lab}", transform=self.ax.transAxes, fontsize=9, color=col,
                         weight="bold", bbox=dict(fc="white", ec="none", pad=1))

    # -------- scenes
    def intro(self):
        self.title.set_text("What will the temperature be?")
        self.sub.set_text("At every moment 'now' we want the temperature for the next 48 hours.\n"
                          "We know the past and the sun ahead; the rest of the future is unknown.")
        out = []
        for nh in np.arange(-36, 0.1, 1.0):
            self.base(nh, question=True)
            out.append((grab(self.fig), 160))
        return out

    def method1(self):
        self.title.set_text("Method 1 on real data: LightGBM")
        self.sub.set_text("Trained once on earlier years. To forecast, its input is recent values\n"
                          "(mostly the last day, at most a week back) and the sun ahead.")
        out = []
        tr_end = -36

        def draw(p_train, p_in, upto):
            self.base(0)
            x0 = -PAST_SHOW
            if p_train > 0:
                self.bar(x0, x0 + (tr_end - x0) * ease(p_train), 0.72, GREY,
                         "◀ trained on 2005–2021" if p_train >= 1 else "", alpha=0.45)
            if p_in > 0:
                e = ease(p_in)
                self.bar(-24, -24 + 24 * e, 0.28, GREY, "input" if p_in >= 1 else "", alpha=0.95)
                self.bar(0, H * e, 0.28, GREY, "input: sun ahead" if p_in >= 1 else "", alpha=0.6)
                for a_ in (self.ax, self.ax_d):
                    a_.axvspan(-24, -24 + 24 * e, color=GREY, alpha=0.12, lw=0)
                self.ax_s.axvspan(-24, -24 + 24 * e, color=GREY, alpha=0.12, lw=0)
                self.ax_s.axvspan(0, H * e, color=GREY, alpha=0.12, lw=0)
            if upto > 0:
                self.fan(self.lgbm, GREY, self.nows[0], upto)
                self.legend([("LightGBM forecast: median and 80% band", GREY)])
            return grab(self.fig)

        for k in range(1, 13):
            out.append((draw(k / 12, 0, 0), 90))
        out[-1] = (out[-1][0], 600)
        for k in range(1, 9):
            out.append((draw(1, k / 8, 0), 90))
        out[-1] = (out[-1][0], 600)
        for L in range(6, H + 1, 6):
            out.append((draw(1, 1, L), 165))
        out[-1] = (out[-1][0], 3000)
        return out

    def method2(self):
        self.title.set_text(f"Method 2 on real data: a {TSFM_NAME}")
        self.sub.set_text("No training on our data. Its input is the recent weeks (the context:\n"
                          "x_context, y_context) plus the sun ahead (x_test).")
        out = []
        ctx = 60

        def draw(p_ctx, p_pred, upto):
            self.base(0)
            if p_ctx > 0:
                e = ease(p_ctx)
                self.bar(-ctx * e, 0, 0.72, ORANGE, "◀ input: context, the last 6 weeks" if p_ctx >= 1 else "", alpha=0.9,
                         lab_x=-ctx + 1.5)
                for a_ in (self.ax, self.ax_s, self.ax_d):
                    a_.axvspan(-ctx * e, 0, color=ORANGE, alpha=0.10, lw=0)
            if p_pred > 0:
                e = ease(p_pred)
                self.bar(0, H * e, 0.28, ORANGE, "input: sun ahead (x_test)" if p_pred >= 1 else "", alpha=0.6)
                self.ax_s.axvspan(0, H * e, color=ORANGE, alpha=0.12, lw=0)
            if upto > 0:
                self.fan(self.tsfm, ORANGE, self.nows[0], upto)
                self.legend([(f"{TSFM_NAME} (Timestral-209M): median and 80% band", ORANGE)])
            return grab(self.fig)

        for k in range(1, 13):
            out.append((draw(k / 12, 0, 0), 90))
        out[-1] = (out[-1][0], 600)
        for k in range(1, 9):
            out.append((draw(1, k / 8, 0), 90))
        out[-1] = (out[-1][0], 500)
        for L in range(6, H + 1, 6):
            out.append((draw(1, 1, L), 165))
        out[-1] = (out[-1][0], 3000)
        return out

    def roll(self):
        self.title.set_text("Time rolls on")
        self.sub.set_text("The truth comes in, and at every 00 and 12 UTC both make a new forecast.\n"
                          "The benchmark scores thousands of these: 32 stations, two years.")
        out = []
        for nh in np.arange(0.5, 36.1, 1.0):
            self.base(nh)
            i = int(nh // 12)
            self.fan(self.lgbm, GREY, self.nows[i], alpha=0.14)
            self.fan(self.tsfm, ORANGE, self.nows[i], alpha=0.14)
            self.legend([(TSFM_NAME, ORANGE), ("LightGBM", GREY)])
            out.append((grab(self.fig), 185))
        out[-1] = (out[-1][0], 2200)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-06-12T00")
    a = ap.parse_args()
    plt = setup()
    data = Data(plt, a.start)
    scenes = [data.intro()] + overview_diagrams(plt, data) + [data.method1(), data.method2(), data.roll()]
    frames = []
    for i, sc in enumerate(scenes):
        if frames:
            frames += slide(frames[-1][0], sc[0][0])
        frames += sc
    frames += slide(frames[-1][0], scenes[0][0][0])  # loop back smoothly
    out = Path("blog/figures/timeseries.gif")
    out.parent.mkdir(parents=True, exist_ok=True)
    imgs = [f.quantize(colors=48, method=Image.Quantize.MEDIANCUT) for f, _ in frames]
    imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=[t for _, t in frames], loop=0, optimize=True)
    print("->", out, len(frames), "frames,", round(sum(t for _, t in frames) / 1000, 1), "s,",
          round(out.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
