import matplotlib.pyplot as plt
from cycler import cycler


# fully copied from what we used in project 2

# we use Paul tol's bright color scheme for the plots
Colors = (
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CCBB44",
    "#66CCEE",
    "#AA3377",
    "#BBBBBB",
)


def plot_style():
    plt.style.use("seaborn-v0_8-darkgrid")

    plt.rcParams.update({
        "axes.prop_cycle": cycler(color=Colors),

        "font.family": "serif",
        "font.size": 14,
        "axes.labelsize": 16,
        "axes.titlesize": 18,
        "legend.fontsize": 12,
        "figure.figsize": (8, 6),
        "axes.grid": True,
        "grid.alpha": 0.9,
        "grid.linestyle": "solid",
        "text.usetex": False,
        "mathtext.fontset": "cm",
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "xtick.major.size": 6,
        "xtick.minor.size": 3,
        "ytick.major.size": 6,
        "ytick.minor.size": 3,
        "xtick.major.width": 1.0,
        "xtick.minor.width": 0.75,
        "ytick.major.width": 1.0,
        "ytick.minor.width": 0.75,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.color": "black",
        "ytick.color": "black",
    })


legend_style = dict(frameon=True, facecolor="lightgray", edgecolor="gray", framealpha=0.7)
markers = ("o", "x", "^", "v", "d", "s")
