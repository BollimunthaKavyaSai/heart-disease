"""Shared figure style (Reviewer 2: readability).

Figures are drawn at their final printed size (at most 17.5 cm wide), so the font
sizes below are the sizes that appear in print (7-9.5 pt). Output: 600 dpi PNG + vector PDF."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import FIG

PALETTE = {"LR": "#4C78A8", "RF": "#59A14F", "XGB": "#F28E2B", "SVM": "#B07AA1",
           "KNN": "#9C755F", "DT": "#BAB0AC", "CatBoost": "#EDC948",
           "HardVote": "#76B7B2", "SoftVote": "#86BCB6", "F1-W": "#FF9DA7", "Opt-W": "#D37295", "AHEM-LC (Platt)": "#333333",
           "Stacking": "#79706E", "AHEM-LC": "#E15759", "AHEM-LC-T": "#C21E25"}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "figure.titlesize": 9.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
        "lines.linewidth": 1.3, "axes.linewidth": 0.8, "legend.frameon": False,
        "figure.dpi": 110, "savefig.dpi": 600, "axes.spines.top": False,
        "axes.spines.right": False, "font.family": "DejaVu Sans",
    })


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
