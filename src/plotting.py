"""Shared figure style: large fonts, 600 dpi PNG + vector PDF (Reviewer 2: readability)."""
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
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
        "figure.dpi": 110, "savefig.dpi": 600, "axes.spines.top": False,
        "axes.spines.right": False, "font.family": "DejaVu Sans",
    })


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
