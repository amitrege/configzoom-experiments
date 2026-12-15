"""Shared plotting style for the paper's experiment figures."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# colorblind-friendly palette
C = {
    "pz":   "#0072B2",   # ConfigZoom (blue)
    "base": "#D55E00",   # baseline (vermillion)
    "cent": "#009E73",   # centralized (green)
    "theory":"#000000",  # theory (black dashed)
    "grey": "#999999",
}


def setup():
    plt.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 200,
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12.5,
        "legend.fontsize": 10.5,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "axes.grid": True,
        "grid.alpha": 0.30,
        "grid.linewidth": 0.6,
        "lines.linewidth": 2.0,
        "lines.markersize": 6.0,
        "axes.axisbelow": True,
        "figure.autolayout": False,
        "mathtext.fontset": "cm",
        "font.family": "serif",
    })


def slope_label(x, y, lo=0):
    import numpy as np
    x = np.asarray(x); y = np.asarray(y)
    s = np.polyfit(np.log(x[lo:]), np.log(y[lo:]), 1)[0]
    return s
