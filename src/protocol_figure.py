"""Fig. 1: leakage-free evaluation design (drawn with matplotlib, no external tools)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .plotting import save, style


def box(ax, x, y, w, h, text, fc, ec="#333", fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.4, color="#333"))


def run():
    style()
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13); ax.set_ylim(0, 7.4); ax.axis("off")
    box(ax, 0.2, 5.9, 3.0, 1.2, "Data sources\nD1 Cleveland (303 x 13)\nD2 Kaggle de-dup (918 x 11)\nUCI centres (H, S, VA)", "#E8EEF7")
    box(ax, 0.2, 4.3, 3.0, 1.2, "Provenance audit\nduplicates, overlap,\nmissingness, coding", "#E8EEF7")
    arrow(ax, 1.7, 5.9, 1.7, 5.5)
    box(ax, 0.2, 2.2, 3.0, 1.7, "Outer split\nP1: 10 x 5-fold stratified CV\nP2: locked 80/20 (seed 42)\nP3: train centre(s) ->\n      external centre", "#FFF4D6", bold=False)
    arrow(ax, 1.7, 4.3, 1.7, 3.9)
    # development box
    ax.add_patch(FancyBboxPatch((3.7, 0.35), 6.6, 6.75, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#F3FAF3", ec="#2E7D32", lw=2, ls="--"))
    ax.text(7.0, 6.85, "DEVELOPMENT DATA ONLY (test labels never seen)", ha="center", fontsize=11,
            fontweight="bold", color="#2E7D32")
    box(ax, 4.0, 5.55, 6.0, 0.95, "Pipeline fitted per fold: median/mode imputation -> SMOTENC (fit only)\n-> standardise + one-hot -> learner", "#FFFFFF", fs=9.5)
    box(ax, 4.0, 4.35, 6.0, 0.95, "Inner stratified 5-fold CV: grid search (47 configs, OOF log-loss)\n-> out-of-fold probabilities of RF, XGB, LR (+ SVM, KNN, DT, CatBoost)", "#FFFFFF", fs=9.5)
    arrow(ax, 7.0, 5.55, 7.0, 5.3)
    box(ax, 4.0, 2.65, 2.9, 1.4, "Combiners from OOF\nhard/soft/fixed voting\nmetric-weighted (AHEM v1)\nOpt-W, stacking", "#FFFFFF", fs=9.2)
    box(ax, 7.1, 2.65, 2.9, 1.4, "AHEM-LC\nlocal OOF Brier in k-NN\nneighbourhood; select\nk, gamma (gamma=0 = soft vote)", "#FDE2E2", fs=9.2)
    arrow(ax, 5.45, 4.35, 5.45, 4.05); arrow(ax, 8.55, 4.35, 8.55, 4.05)
    box(ax, 4.0, 0.6, 6.0, 1.65, "Operating point on OOF: largest t with sensitivity >= 0.90\nPlatt recalibration on OOF\nRefit selected learners on all development data", "#FFFFFF", fs=9.5)
    arrow(ax, 5.45, 2.65, 5.45, 2.25); arrow(ax, 8.55, 2.65, 8.55, 2.25)
    arrow(ax, 3.2, 3.05, 3.7, 3.05)
    box(ax, 10.8, 2.5, 2.0, 2.3, "Evaluation\n(once)\n\nAUC, PR-AUC,\nsens/spec, NPV,\nMCC, Brier,\ncalibration,\nperm. importance", "#E3F2FD", fs=9.2)
    arrow(ax, 10.0, 1.4, 11.8, 2.5)
    box(ax, 10.8, 5.3, 2.0, 1.3, "Statistics\ncorrected t-test\n+ Holm; DeLong;\nMcNemar; CIs", "#E3F2FD", fs=9.2)
    arrow(ax, 11.8, 4.8, 11.8, 5.3)
    save(fig, "F_protocol")


if __name__ == "__main__":
    run()
