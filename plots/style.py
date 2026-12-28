"""Shared look for the blog figures: one categorical order (validated: blue, orange, aqua pass all-pairs CVD),
grey for references, thin marks, recessive axes, direct labels instead of colour-only identity."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, GREY_LIGHT = "#8c8c8c", "#d9d9d9"
TEXT, TEXT_2 = "#191919", "#666666"

# fixed colour per entity, everywhere in the post
COLOR = {
    "ours": BLUE, "ours-5M": BLUE,
    "timestral-209M": ORANGE, "chronos-2": ORANGE,  # "the best big TSFM" slot
    "timestral-5M": AQUA, "lgbm-window": GREY,  # LightGBM is grey everywhere; dashed = trained on 17 years
    "lightgbm": GREY,
}
LABEL = {
    "ours-5M": "Ours (5M, synthetic only)", "ours": "Ours (5M)",
    "timestral-209M": "Timestral-209M (best big TSFM)", "timestral-5M": "Timestral-5M (Mistral)",
    "chronos-2": "Chronos-2", "lgbm-window": "LightGBM on the window only",
    "lightgbm": "LightGBM (17 years of history)",
}


def setup():
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": GREY_LIGHT, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "lines.linewidth": 2, "lines.markersize": 6, "legend.frameon": False,
    })
    return plt
