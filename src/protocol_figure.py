"""Fig. 1: leakage-free evaluation design (drawn with matplotlib, no external tools).

Drawn at its printed size (17.5 cm wide) so that box text prints at 7-8 pt.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .plotting import save, style

FS = 7.0


def box(ax, x, y, w, h, text, fc, ec="#333", fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#333"))


def run():
    style()
    fig, ax = plt.subplots(figsize=(6.9, 5.3))
    ax.set_xlim(0, 13); ax.set_ylim(0, 7.4); ax.axis("off")
    box(ax, 0.1, 5.75, 3.1, 1.35, "Data sources\nD1 Cleveland (303 × 13)\nD2 Kaggle de-dup (918 × 11)\nUCI centres (H, S, VA)", "#E8EEF7")
    box(ax, 0.1, 4.2, 3.1, 1.15, "Provenance audit\nduplicates, overlap,\nmissingness, coding", "#E8EEF7")
    arrow(ax, 1.65, 5.75, 1.65, 5.35)
    box(ax, 0.1, 2.05, 3.1, 1.75, "Outer split\nP1: 10 × 5-fold stratified CV\nP2: locked 80/20 (seed 42)\nP3: train centre(s) →\nexternal centre", "#FFF4D6")
    arrow(ax, 1.65, 4.2, 1.65, 3.8)
    # development box
    ax.add_patch(FancyBboxPatch((3.6, 0.3), 6.8, 6.85, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#F3FAF3", ec="#2E7D32", lw=1.4, ls="--"))
    ax.text(7.0, 6.88, "DEVELOPMENT DATA ONLY (test labels never seen)", ha="center", fontsize=7.5,
            fontweight="bold", color="#2E7D32")
    box(ax, 3.85, 5.5, 6.3, 1.05, "Pipeline fitted per fold:\nmedian/mode imputation → SMOTENC (fit only)\n→ standardise + one-hot → learner", "#FFFFFF")
    box(ax, 3.85, 4.15, 6.3, 1.05, "Inner stratified 5-fold CV: grid search\n(47 configurations, OOF log-loss) → out-of-fold probabilities\nof RF, XGB, LR (+ SVM, KNN, DT, CatBoost)", "#FFFFFF")
    arrow(ax, 7.0, 5.5, 7.0, 5.2)
    box(ax, 3.85, 2.45, 3.05, 1.4, "Combiners from OOF\nhard / soft / fixed voting\nmetric-weighted (AHEM v1)\nOpt-W, stacking", "#FFFFFF")
    box(ax, 7.1, 2.45, 3.05, 1.4, "AHEM-LC\nlocal OOF Brier in k-NN\nneighbourhood; select k, γ\n(γ = 0 → soft voting)", "#FDE2E2")
    arrow(ax, 5.37, 4.15, 5.37, 3.85); arrow(ax, 8.62, 4.15, 8.62, 3.85)
    box(ax, 3.85, 0.55, 6.3, 1.55, "Operating point on OOF: largest t with sensitivity ≥ 0.90\nPlatt recalibration on OOF\nRefit selected learners on all development data", "#FFFFFF")
    arrow(ax, 5.37, 2.45, 5.37, 2.1); arrow(ax, 8.62, 2.45, 8.62, 2.1)
    arrow(ax, 3.2, 2.95, 3.6, 2.95)
    box(ax, 10.7, 2.3, 2.2, 2.6, "Evaluation (once)\n\nAUC, PR-AUC,\nsens / spec, NPV,\nMCC, Brier,\ncalibration,\nperm. importance", "#E3F2FD")
    arrow(ax, 10.15, 1.3, 11.8, 2.3)
    box(ax, 10.7, 5.25, 2.2, 1.45, "Statistics\ncorrected t-test\n+ Holm; DeLong;\nMcNemar; CIs", "#E3F2FD")
    arrow(ax, 11.8, 4.9, 11.8, 5.25)
    save(fig, "F_protocol")


if __name__ == "__main__":
    run()
