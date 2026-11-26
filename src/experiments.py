"""Experiment protocols.  Usage:  python -m src.experiments <protocol>

cv           repeated (10x) stratified 5-fold outer CV; full nested development cycle
             in every outer fold (tuning, weights, stacking, LC, threshold); D1 and D2.
holdout      the locked 80/20 split of the original paper (seed 42) for D1 and D2,
             plus D2 *with* duplicates to quantify duplicate-induced optimism.
external     cross-institution validation on UCI sources (11 shared features):
             train Cleveland -> test Hungary / Switzerland / VA, and leave-one-centre-out.
resampling   resampling ablation (none / SMOTE / SMOTENC / class-weight), paper
             hyper-parameters, repeated CV, ensemble members only.
original     reproduction of the original submission's pipeline (global imputation,
             test-set F1 weights) on 100 random 80/20 splits of D1 to show split variability.
"""
import pickle
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from .config import N_JOBS, OUTER_FOLDS, OUTER_REPEATS, RESULTS, SEED, TEST_SIZE
from .core import run_cycle
from .data import FEATURES_11, CENTRES, load_d1, load_d2, load_multicentre
from .pipeline import ENSEMBLE_BASE

RAW_OUT = RESULTS / "raw"
RAW_OUT.mkdir(exist_ok=True, parents=True)


def _strip(res):
    """Keep only what analysis needs (probabilities, thresholds, weights, params)."""
    out = {"members": res["members"], "combine_s": res.get("combine_s"),
           "perm_importance": res.get("perm_importance"),
           "rf_impurity_importance": res.get("rf_impurity_importance"), "methods": {}}
    for k, v in res["methods"].items():
        out["methods"][k] = {"p_test": np.asarray(v["p_test"], float),
                             "p_oof": np.asarray(v["p_oof"], float),
                             "thr_sens": v.get("thr_sens"), "info": v.get("info", {})}
    return out


def _cv_job(X, y, tr, te, rep, fold, seed, kw):
    r = run_cycle(X.iloc[tr], y.iloc[tr], X.iloc[te], seed=seed, y_te=y.iloc[te].values, **kw)
    r = _strip(r)
    r.update(rep=rep, fold=fold, test_idx=te, y_test=y.iloc[te].values, y_oof=y.iloc[tr].values)
    return r


def repeated_cv(X, y, tag, **kw):
    rskf = RepeatedStratifiedKFold(n_splits=OUTER_FOLDS, n_repeats=OUTER_REPEATS, random_state=SEED)
    jobs = [(tr, te, i // OUTER_FOLDS, i % OUTER_FOLDS) for i, (tr, te) in enumerate(rskf.split(X, y))]
    t0 = time.time()
    res = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(_cv_job)(X, y, tr, te, rep, fold, SEED + rep, kw) for tr, te, rep, fold in jobs)
    print(f"[{tag}] {len(res)} outer folds in {time.time() - t0:.0f}s")
    pickle.dump({"tag": tag, "n": len(y), "folds": res}, open(RAW_OUT / f"cv_{tag}.pkl", "wb"))
    return res


def protocol_cv():
    X1, y1 = load_d1()
    repeated_cv(X1, y1, "D1", perm_importance=True)
    X2, y2 = load_d2(True)
    repeated_cv(X2, y2, "D2", perm_importance=True)


def _holdout_job(X, y, tag):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    r = _strip(run_cycle(Xtr, ytr, Xte, seed=SEED, perm_importance=True, y_te=yte.values))
    r.update(tag=tag, y_test=yte.values, y_oof=ytr.reset_index(drop=True).values,
             X_test=Xte.reset_index(drop=True), X_train=Xtr.reset_index(drop=True))
    return r


def protocol_holdout():
    X1, y1 = load_d1()
    X2, y2 = load_d2(True)
    X2d, y2d = load_d2(False)
    res = Parallel(n_jobs=3)(delayed(_holdout_job)(X, y, t) for X, y, t in
                             [(X1, y1, "D1"), (X2, y2, "D2"), (X2d, y2d, "D2_with_duplicates")])
    pickle.dump({r["tag"]: r for r in res}, open(RAW_OUT / "holdout.pkl", "wb"))


def _ext_job(train_centres, test_centre, mc):
    tr = mc[mc.centre.isin(train_centres)]
    te = mc[mc.centre == test_centre]
    r = _strip(run_cycle(tr[FEATURES_11], tr["target"], te[FEATURES_11], seed=SEED))
    r.update(train="+".join(train_centres), test=test_centre, y_test=te["target"].values,
             y_oof=tr["target"].values)
    return r


def protocol_external():
    mc = load_multicentre()
    cs = list(CENTRES)
    jobs = [(["Cleveland"], c) for c in cs[1:]]                    # Experiment A
    jobs += [([o for o in cs if o != c], c) for c in cs]            # leave-one-centre-out
    res = Parallel(n_jobs=N_JOBS)(delayed(_ext_job)(a, b, mc) for a, b in jobs)
    pickle.dump(res, open(RAW_OUT / "external.pkl", "wb"))


def protocol_resampling():
    for tag, (X, y) in {"D1": load_d1(), "D2": load_d2(True)}.items():
        for rs in ["none", "smote", "smotenc", "classweight"]:
            repeated_cv(X, y, f"resampling_{tag}_{rs}", resampler=rs, tune=False, models=ENSEMBLE_BASE)


# ----------------------------------------------------------------------------
# Reproduction of the ORIGINAL pipeline (final_2.py of the submission), including
# its two leakage points, to quantify split variability (Reviewer 2: multiple runs).
# ----------------------------------------------------------------------------
def _original_once(X, y, seed):
    from imblearn.over_sampling import SMOTE
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier
    Xf = X.fillna(X.median())                                  # leakage 1: global imputation
    Xtr, Xte, ytr, yte = train_test_split(Xf, y, test_size=0.2, random_state=seed, stratify=y)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    Xtr, ytr = SMOTE(random_state=42).fit_resample(Xtr, ytr)
    ms = {"RF": RandomForestClassifier(n_estimators=700, max_depth=7, random_state=42, n_jobs=1),
          "XGB": XGBClassifier(n_estimators=800, max_depth=3, learning_rate=0.02, n_jobs=1,
                               eval_metric="logloss", verbosity=0),
          "LR": LogisticRegression(max_iter=2000)}
    P = {k: m.fit(Xtr, ytr).predict_proba(Xte)[:, 1] for k, m in ms.items()}
    w = {k: f1_score(yte, P[k] > .5) for k in P}               # leakage 2: test-set F1 weights
    s = sum(w.values())
    pf = sum(w[k] / s * P[k] for k in P)
    out = {"seed": seed}
    for k in list(P) + ["AHEM_original"]:
        p = pf if k == "AHEM_original" else P[k]
        yhat = (p > .5).astype(int)
        out[f"{k}_acc"] = (yhat == yte.values).mean()
        out[f"{k}_rec"] = yhat[yte.values == 1].mean()
    return out


def protocol_original():
    X, y = load_d1()
    rows = Parallel(n_jobs=N_JOBS)(delayed(_original_once)(X, y, s) for s in range(100))
    pd.DataFrame(rows).to_csv(RESULTS / "original_pipeline_100_splits.csv", index=False)


if __name__ == "__main__":
    which = sys.argv[1:] or ["holdout", "original", "external", "cv", "resampling"]
    for w in which:
        t = time.time()
        globals()[f"protocol_{w}"]()
        print(f"== {w} done in {time.time() - t:.0f}s")
