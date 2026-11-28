"""Uncertainty of the external-validation advantage of AHEM-LC-DV (descriptive check).

For each of the seven cross-institution settings, patients in the test centre are
resampled with replacement (2,000 bootstrap replicates); the paired AUC difference
between AHEM-LC-DV and each comparator is averaged over the seven settings.  The test
sets of the Cleveland-trained and leave-one-centre-out analyses overlap (the same
external centres), so the interval is approximate and the analysis is descriptive.

Usage: python -m src.diverse_external_ci
"""
import pickle

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import N_JOBS, RESULTS, SEED, TAB
from .data import FEATURES_11, load_multicentre
from .diverse import BASE, _combine, _specialists
from .stats import fast_auc

RAW = RESULTS / "raw"
COMP = ["LR", "RF", "XGB", "SVM", "CatBoost", "SoftVote", "F1-W", "Stacking", "AHEM-LC"]


def _preds(f, mc):
    tr = mc[mc.centre.isin(f["train"].split("+"))]; te = mc[mc.centre == f["test"]]
    Xtr, Xte = tr[FEATURES_11].reset_index(drop=True), te[FEATURES_11].reset_index(drop=True)
    spec = _specialists(Xtr, tr["target"].values, Xte, SEED)
    res, _ = _combine(Xtr, tr["target"].values, Xte, {n: f["methods"][n]["p_oof"] for n in BASE},
                      {n: f["methods"][n]["p_test"] for n in BASE}, spec, SEED)
    P = {m: f["methods"][m]["p_test"] for m in COMP}
    P["AHEM-LC-DV"] = res["AHEM-LC-DV"][1]
    return f["y_test"], P


def run(n_boot=2000):
    mc = load_multicentre()
    E = pickle.load(open(RAW / "external.pkl", "rb"))
    sets = Parallel(n_jobs=N_JOBS)(delayed(_preds)(f, mc) for f in E)
    rng = np.random.default_rng(SEED)
    diffs = {c: np.zeros(n_boot) for c in COMP}
    point = {c: np.mean([fast_auc(y, P["AHEM-LC-DV"]) - fast_auc(y, P[c]) for y, P in sets]) for c in COMP}
    for b in range(n_boot):
        per = {c: [] for c in COMP}
        for y, P in sets:
            idx = rng.integers(0, len(y), len(y))
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            a = fast_auc(yb, P["AHEM-LC-DV"][idx])
            for c in COMP:
                per[c].append(a - fast_auc(yb, P[c][idx]))
        for c in COMP:
            diffs[c][b] = np.mean(per[c])
    rows = []
    for c in COMP:
        lo, hi = np.percentile(diffs[c], [2.5, 97.5])
        rows.append({"comparison": f"AHEM-LC-DV − {c}", "mean external AUC difference": round(point[c], 4),
                     "95% bootstrap CI": f"[{lo:.4f}, {hi:.4f}]", "P(difference ≤ 0)": round(float((diffs[c] <= 0).mean()), 4)})
    T = pd.DataFrame(rows)
    T.to_csv(TAB / "T_diverse_external_ci.csv", index=False)
    print(T.to_string(index=False))


if __name__ == "__main__":
    run()
