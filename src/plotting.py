"""Shared figure style (Reviewer 2: readability).

Figures are drawn at their final printed size (at most 17.5 cm wide), so the font
sizes below are the sizes that appear in print (8-9 pt; at least 7.5 pt for dense annotations).
Following the journal's artwork guidelines, figure-level titles are not drawn inside the
illustrations (the caption carries that information); panel titles identify panels only.
Output: 600 dpi PNG + vector PDF."""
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
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "figure.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "lines.linewidth": 1.3, "axes.linewidth": 0.8, "legend.frameon": False,
        "figure.dpi": 110, "savefig.dpi": 600, "axes.spines.top": False,
        "axes.spines.right": False, "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    })


NO_TITLE = ("F_importance_", "F_lc_weights_", "F_original_split_variability", "F_dca_",
            "F_external_auc", "F_missingness_by_centre")


def save(fig, name):
    # figure-level titles belong in the caption, not inside the illustration
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.set_text("")
    if name.startswith(NO_TITLE):
        for ax in fig.axes:
            ax.set_title("")
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
