"""Overview slides for the section-1 GIF: the two methods as cards with real De Bilt data inside.

    PYTHONPATH=. python -m plots.overview [--out DIR]     # final state of each slide as PNG
Used by plots.gif_timeseries (diagrams(plt, data) -> list of scenes of (image, ms)).
"""

import argparse
from pathlib import Path

import numpy as np
from matplotlib import patheffects as pe
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from plots.style import AQUA, GREY, GREY_LIGHT, ORANGE, TEXT, TEXT_2, setup

W, HGT, DPI = 9, 5.6, 80
TITLE_FS = 18
HEAD = 0.062  # card header height (figure fraction)
ARROW = "#4a4a4a"
HALO = [pe.withStroke(linewidth=3.5, foreground="white")]


def ease(t):
    return 0.5 - 0.5 * np.cos(np.pi * np.clip(t, 0, 1))


def grab(fig):
    from PIL import Image
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())


# ---------------------------------------------------------------- building blocks
def card(fig, ax, x, y, w, h, head, color, a=1.0, caption=None, head_fs=13):
    """White card with a coloured header strip. Returns the content rect (figure coords)."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.018", fc="white", ec=color,
                                lw=1.8, alpha=a, zorder=2))
    ax.add_patch(FancyBboxPatch((x, y + h - HEAD), w, HEAD, boxstyle="round,pad=0,rounding_size=0.018", fc=color,
                                ec=color, lw=1.8, alpha=a, zorder=3))
    ax.text(x + w / 2, y + h - HEAD / 2, head, ha="center", va="center", fontsize=head_fs, color="white",
            weight="bold", alpha=a, zorder=4)
    if caption:
        ax.text(x + w / 2, y - 0.012, caption, ha="center", va="top", fontsize=9, color=TEXT_2, alpha=a,
                linespacing=1.25, path_effects=HALO)
    return [x + 0.012, y + 0.012, w - 0.024, h - HEAD - 0.022]


def mini(fig, rect, a=1.0):
    m = fig.add_axes(rect)
    m.set_axis_off()
    m.patch.set_alpha(0)
    return m


def arrow(ax, p, q, a=1.0, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=0.7,head_width=0.45", mutation_scale=18,
                                 color=ARROW, lw=2.6, alpha=a, zorder=5, connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=0, shrinkB=0))


def note(ax, x, y, s, a=1.0, **kw):
    kw = {"ha": "center", "fontsize": 11, "color": TEXT_2, "path_effects": HALO, **kw}
    ax.text(x, y, s, alpha=a, **kw)


def tree_icon(m, x0, a, color):
    """A small decision tree drawn in axes coords [x0, x0+0.3]."""
    nodes = {0: (x0 + 0.15, 0.85), 1: (x0 + 0.07, 0.5), 2: (x0 + 0.23, 0.5),
             3: (x0 + 0.03, 0.15), 4: (x0 + 0.11, 0.15), 5: (x0 + 0.19, 0.15), 6: (x0 + 0.27, 0.15)}
    for p, c in [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)]:
        m.plot(*zip(nodes[p], nodes[c]), color=GREY, lw=1.4, alpha=a)
    for k, (x, y) in nodes.items():
        m.plot(x, y, "o", ms=7 if k < 3 else 5.5, color=color if k < 3 else GREY_LIGHT, mec="white", alpha=a)


# ---------------------------------------------------------------- data for the cards
class CardData:
    def __init__(self, data):
        self.T, self.TD, self.sun, self.h = data.T, data.TD, data.sun, data.hours
        d, p0 = data.d, data.p0
        self.ctxT = d.values[260]["T"][p0 - 1024:p0]
        self.ctxTD = d.values[260]["TD"][p0 - 1024:p0]
        self.lg = data.lgbm[data.nows[0]]
        self.ts = data.tsfm[data.nows[0]]

    def seg(self, arr, a, b):
        i = np.searchsorted(self.h, a)
        j = np.searchsorted(self.h, b)
        return self.h[i:j], arr[i:j]


# ---------------------------------------------------------------- slides
def classical(fig, ax, D, prog):
    B = GREY
    e = [ease(p) for p in prog]
    # 1. training examples (a deck of x -> y pairs)
    if e[0] > 0:
        a = e[0]
        r = card(fig, ax, 0.03, 0.47, 0.3, 0.33, "training data:  $x_{train} \\rightarrow y_{train}$", B, a,
                 "millions of pairs from 2005–2021:\nlast 24 h, sun at target time -> value 18 h later")
        for k, o in enumerate([-80, -56, -32]):
            off = 0.016 * (2 - k)
            rr = [r[0] + off * 1.6, r[1] + off, r[2] - 0.05, r[3] - 0.045]
            m = fig.add_axes(rr)
            m.set_zorder(5 + k)
            m.set_xticks([]), m.set_yticks([]), m.grid(False)
            m.set_facecolor("white")
            m.patch.set_alpha(a)
            for sp in m.spines.values():
                sp.set_visible(True), sp.set_color(GREY_LIGHT), sp.set_alpha(a)
            x, y = D.seg(D.T, o - 24, o + 1)
            xs, ys = D.seg(D.sun, o - 24, o + 19)
            yt = float(np.interp(o + 18, D.h, D.T))
            m.plot(x, y, color=TEXT, lw=1.6, alpha=a)
            m.plot(xs, np.interp(ys, (ys.min(), ys.max()), (np.nanmin(y) - 6, np.nanmin(y) - 2)), color=AQUA,
                   lw=1.2, alpha=a * (1 if k == 2 else 0.4))
            m.annotate("", (o + 18, yt), (o, y[-1]), arrowprops=dict(arrowstyle="-|>", color=B, lw=1.3,
                                                                       connectionstyle="arc3,rad=-0.3", alpha=a))
            m.plot(o + 18, yt, "o", color=B, ms=6, alpha=a)
            m.set_xlim(o - 27, o + 23)
            m.set_ylim(np.nanmin(y) - 7, max(np.nanmax(y), yt) + 1.5)
    # 2. fit
    if e[1] > 0:
        a = e[1]
        arrow(ax, (0.345, 0.635), (0.395, 0.635), a)
        r = card(fig, ax, 0.4, 0.5, 0.22, 0.27, "fit  $\\hat\\theta$", B, a, None)
        note(ax, 0.51, r[1] + 0.005, "LightGBM: hundreds of trees", a, fontsize=9)
        m = mini(fig, [r[0], r[1] + 0.035, r[2], r[3] - 0.035])
        for k in range(3):
            tree_icon(m, 0.03 + k * 0.33, a, B)
        m.set_xlim(0, 1), m.set_ylim(0, 1)
    # 3. input -> model
    if e[2] > 0:
        a = e[2]
        r = card(fig, ax, 0.03, 0.1, 0.3, 0.27, "input:  $x_{test}$", B, a, None)
        m = mini(fig, r)
        x, y = D.seg(D.T, -24, 1)
        xs, ys = D.seg(D.sun, -24, 49)
        m.plot(x, y, color=TEXT, lw=1.8, alpha=a)
        m.plot(xs, np.interp(ys, (ys.min(), ys.max()), (np.nanmin(y) - 7, np.nanmin(y) - 2)), color=AQUA, lw=1.4,
               alpha=a)
        m.axvline(0, color=TEXT, lw=1, alpha=a)
        m.text(-23, np.nanmax(y) + 0.5, "last 24 h", fontsize=8.5, color=TEXT_2, alpha=a, path_effects=HALO)
        m.text(2, np.nanmin(y) - 1.7, "sun ahead", fontsize=8.5, color=AQUA, alpha=a, path_effects=HALO)
        m.text(1, np.nanmax(y) + 0.5, "now", fontsize=8.5, color=TEXT, alpha=a, path_effects=HALO)
        m.set_xlim(-26, 50)
        m.set_ylim(np.nanmin(y) - 7.5, np.nanmax(y) + 2.5)
        arrow(ax, (0.51, 0.495), (0.51, 0.345), a)
        arrow(ax, (0.345, 0.225), (0.415, 0.225), a)
        card(fig, ax, 0.42, 0.135, 0.18, 0.2, "model", B, a, None)
        note(ax, 0.51, 0.19, "$f_{\\hat\\theta}$", a, fontsize=22, color=TEXT, va="center")
    # 4. forecast
    if e[3] > 0:
        a = e[3]
        arrow(ax, (0.612, 0.225), (0.66, 0.225), a)
        r = card(fig, ax, 0.665, 0.1, 0.15, 0.27, "$\\hat y_{test}$", B, a, "forecast")
        m = mini(fig, r)
        f = D.lg
        m.fill_between(f.lead, f.q10, f.q90, color=B, alpha=0.2 * a, lw=0)
        m.plot(f.lead, f.q50, color=B, lw=1.8, alpha=a)
    # 5. evaluate
    if e[4] > 0:
        a = e[4]
        arrow(ax, (0.825, 0.225), (0.85, 0.225), a)
        r = card(fig, ax, 0.855, 0.1, 0.125, 0.27, "evaluate", GREY, a, "vs. the truth")
        m = mini(fig, r)
        f = D.lg
        x, y = D.seg(D.T, 1, 49)
        m.plot(f.lead, f.q50, color=B, lw=1.6, alpha=a)
        m.plot(x, y, color=TEXT, lw=1.4, ls=(0, (2, 1.5)), alpha=a)
        m.fill_between(f.lead, f.q50, np.interp(f.lead, x, y), color=GREY, alpha=0.25 * a, lw=0)


def tsfm(fig, ax, D, prog):
    O = ORANGE
    e = [ease(p) for p in prog]
    if e[0] > 0:
        a = e[0]
        r = card(fig, ax, 0.03, 0.47, 0.33, 0.33, "input:  $x_{context},\\ y_{context}$", O, a,
                 "the last 6 weeks of your data (1024 h)")
        m = mini(fig, r)
        x = np.arange(-1024, 0)
        m.plot(x, D.ctxTD, color=TEXT_2, lw=0.6, alpha=0.6 * a)
        m.plot(x, D.ctxT, color=TEXT, lw=0.9, alpha=a)
        m.axvline(0, color=TEXT, lw=1, alpha=a)
        m.text(-1015, np.nanmax(D.ctxT) + 1, "temperature, dew point, ...", fontsize=8, color=TEXT_2, alpha=a, path_effects=HALO)
        m.set_ylim(np.nanmin(D.ctxTD) - 1, np.nanmax(D.ctxT) + 4)
    if e[1] > 0:
        a = e[1]
        r = card(fig, ax, 0.03, 0.06, 0.33, 0.3, "input:  $x_{test}$", O, a, "what is known about the next 48 h")
        m = mini(fig, r)
        xs, ys = D.seg(D.sun, 0, 49)
        m.plot(xs, ys, color=AQUA, lw=1.8, alpha=a)
        m.axvline(0, color=TEXT, lw=1, alpha=a)
        m.text(47, ys.min(), "sun ahead", fontsize=9, color=AQUA, alpha=a, ha="right", va="bottom", path_effects=HALO)
        m.set_xlim(-1, 49)
    if e[2] > 0:
        a = e[2]
        arrow(ax, (0.372, 0.635), (0.432, 0.56), a)
        arrow(ax, (0.372, 0.21), (0.432, 0.3), a)
        r = card(fig, ax, 0.44, 0.2, 0.22, 0.47, "TSFM", O, a, None, head_fs=14)
        m = mini(fig, [r[0], r[1] + 0.12, r[2], r[3] - 0.13])
        rng = np.random.default_rng(3)
        for k in range(9):
            t = np.linspace(0, 1, 120)
            y = (np.sin(2 * np.pi * (t * rng.uniform(1, 6) + rng.uniform())) * rng.uniform(0.2, 0.6)
                 + rng.normal(0, 0.08, 120).cumsum() * 0.3 + k * 1.3)
            m.plot(t, y, color=GREY, lw=0.8, alpha=0.55 * a)
        note(ax, 0.55, r[1] + 0.085, "pretrained on millions\nof other series", a, fontsize=9.5, va="center")
        note(ax, 0.55, r[1] + 0.02, "frozen: nothing is fitted", a, fontsize=9.5, color=O, weight="bold",
             va="center")
    if e[3] > 0:
        a = e[3]
        arrow(ax, (0.672, 0.435), (0.722, 0.435), a)
        r = card(fig, ax, 0.73, 0.27, 0.25, 0.33, "output:  $\\hat y_{test}$", O, a, "forecast for the next 48 h,\n"
                                                                                       "with its uncertainty")
        m = mini(fig, r)
        f = D.ts
        m.fill_between(f.lead, f.q10, f.q90, color=O, alpha=0.2 * a, lw=0)
        m.plot(f.lead, f.q50, color=O, lw=2, alpha=a)


def side_by_side(fig, ax, D, prog):
    e = [ease(p) for p in prog]
    a = e[0]
    if a > 0:
        ax.plot([0.5, 0.5], [0.04, 0.76], color=GREY_LIGHT, lw=1, alpha=a)
        note(ax, 0.25, 0.72, "classical model", a, fontsize=14, color=GREY, weight="bold")
        note(ax, 0.75, 0.72, "time series foundation model", a, fontsize=14, color=ORANGE, weight="bold")
    for side, col, a in (("L", GREY, e[1]), ("R", ORANGE, e[2])):
        if a <= 0:
            continue
        x0 = 0.03 if side == "L" else 0.53
        card(fig, ax, x0, 0.45, 0.16, 0.18, "$x_{train}, y_{train}$", col, a, None, head_fs=11)
        card(fig, ax, x0, 0.15, 0.16, 0.18, "$x_{test}$", col, a, None, head_fs=11)
        if side == "L":
            note(ax, x0 + 0.08, 0.515, "17 years", a, fontsize=10, color=TEXT)
            note(ax, x0 + 0.08, 0.215, "last day + sun", a, fontsize=10, color=TEXT)
            card(fig, ax, 0.24, 0.45, 0.1, 0.18, "fit", col, a, None, head_fs=11)
            note(ax, 0.29, 0.515, "$\\hat\\theta$", a, fontsize=16, color=TEXT)
            arrow(ax, (0.195, 0.54), (0.235, 0.54), a)
            card(fig, ax, 0.24, 0.15, 0.1, 0.18, "model", col, a, None, head_fs=11)
            note(ax, 0.29, 0.21, "$f_{\\hat\\theta}$", a, fontsize=16, color=TEXT)
            arrow(ax, (0.29, 0.44), (0.29, 0.34), a)
            arrow(ax, (0.195, 0.24), (0.235, 0.24), a)
            card(fig, ax, 0.385, 0.15, 0.1, 0.18, "$\\hat y_{test}$", col, a, None, head_fs=12)
            note(ax, 0.435, 0.215, "forecast", a, fontsize=10, color=TEXT)
            arrow(ax, (0.345, 0.24), (0.38, 0.24), a)
            note(ax, 0.25, 0.04, "training data is used to FIT", a, fontsize=11.5, color=TEXT, weight="bold")
        else:
            note(ax, x0 + 0.08, 0.515, "last 6 weeks", a, fontsize=10, color=TEXT)
            note(ax, x0 + 0.08, 0.215, "sun ahead", a, fontsize=10, color=TEXT)
            card(fig, ax, 0.74, 0.25, 0.11, 0.28, "TSFM", col, a, None, head_fs=12)
            note(ax, 0.795, 0.33, "frozen", a, fontsize=10, color=TEXT)
            arrow(ax, (0.695, 0.54), (0.735, 0.46), a)
            arrow(ax, (0.695, 0.24), (0.735, 0.32), a)
            card(fig, ax, 0.885, 0.3, 0.1, 0.18, "$\\hat y_{test}$", col, a, None, head_fs=12)
            note(ax, 0.935, 0.365, "forecast", a, fontsize=10, color=TEXT)
            arrow(ax, (0.855, 0.39), (0.88, 0.39), a)
            note(ax, 0.75, 0.04, "training data is just INPUT", a, fontsize=11.5, color=TEXT, weight="bold")


SLIDES = [
    ("Method 1: fit a model on your history", "e.g. ARIMA, VAR, LightGBM", classical, 5),
    ("Method 2: ask a pretrained time series foundation model", "e.g. Chronos-2, TimesFM, Timestral", tsfm, 4),
    ("Two methods, one function", "$f(x_{train},\\ y_{train},\\ x_{test}) \\rightarrow \\hat y_{test}$", side_by_side, 3),
]


def draw(fig, title, sub, fn, D, prog):
    fig.clf()
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")
    ax.text(0.03, 0.91, title, fontsize=TITLE_FS, weight="bold", color=TEXT)
    math = "$" in sub
    ax.text(0.03, 0.855, sub, fontsize=16 if math else 11, color=TEXT if math else TEXT_2, va="top")
    fn(fig, ax, D, prog)
    return grab(fig)


def diagrams(plt, data, frames_per=5, ms=150, pause=700, hold=3500):
    D = CardData(data)
    fig = plt.figure(figsize=(W, HGT), dpi=DPI)
    scenes = []
    for title, sub, fn, n in SLIDES:
        out = []
        for i in range(n):
            for k in range(1, frames_per + 1):
                prog = [1.0] * i + [k / frames_per] + [0.0] * (n - i - 1)
                out.append((draw(fig, title, sub, fn, D, prog), ms))
            out[-1] = (out[-1][0], pause)
        out[-1] = (out[-1][0], hold if fn is not side_by_side else hold + 2000)
        scenes.append(out)
    plt.close(fig)
    return scenes


def main():
    from plots.gif_timeseries import Data
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="panels", help="folder for the still frames")
    a = ap.parse_args()
    plt = setup()
    data = Data(plt, "2024-06-12T00")
    D = CardData(data)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(W, HGT), dpi=110)
    for i, (title, sub, fn, n) in enumerate(SLIDES):
        draw(fig, title, sub, fn, D, [1.0] * n).save(out / f"overview_{i + 1}.png")
    print("->", out)


if __name__ == "__main__":
    main()
