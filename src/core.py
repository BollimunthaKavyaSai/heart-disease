"""One complete, leakage-free development -> evaluation cycle.

Given a development set (X_tr, y_tr) and an evaluation set (X_te, y_te):
  1. Inner stratified 5-fold CV on the development set ONLY:
       - every configuration in the search space of every base learner produces OOF
         probabilities; the configuration with the lowest OOF log-loss is selected.
  2. Selected configurations are refitted on the full development set and predict
     the evaluation set.
  3. Ensemble weights / stacking meta-model / local-competence neighbourhoods are
     estimated from the selected members' OOF probabilities.
  4. Decision thresholds: 0.5 (default) and the sensitivity-constrained threshold
     chosen on OOF probabilities (target sensitivity fixed a priori).
  5. Optional: permutation importance of the full proposed ensemble on the
     evaluation set (AUC drop).
The evaluation labels y_te are used only to compute metrics in step 6 (outside).
"""
import time
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .config import INNER_FOLDS, SENS_TARGET
from .ensembles import combine_all, LocalCompetence
from .metrics import sensitivity_constrained_threshold
from .pipeline import (ENSEMBLE_BASE, EXTRA_BASELINES, PAPER_PARAMS, SEARCH_SPACE,
                       make_feature_space, make_pipeline)

warnings.filterwarnings("ignore")


def _oof(pipe, X, y, splits):
    p = np.zeros(len(y))
    for tr, va in splits:
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        p[va] = m.predict_proba(X.iloc[va])[:, 1]
    return p


def run_cycle(X_tr, y_tr, X_te, seed, resampler="smotenc", tune=True,
              models=ENSEMBLE_BASE + EXTRA_BASELINES, perm_importance=False,
              perm_repeats=5, y_te=None):
    X_tr = X_tr.reset_index(drop=True)
    y_tr = y_tr.reset_index(drop=True)
    X_te = X_te.reset_index(drop=True)
    cols = list(X_tr.columns)
    splits = list(StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed).split(X_tr, y_tr))

    res = {"members": {}, "methods": {}}
    fitted = {}
    for name in models:
        space = SEARCH_SPACE[name] if tune else [PAPER_PARAMS.get(name, SEARCH_SPACE[name][0])]
        best = None
        for params in space:
            pipe = make_pipeline(name, params, cols, seed, resampler)
            p = _oof(pipe, X_tr, y_tr, splits)
            ll = log_loss(y_tr, np.clip(p, 1e-6, 1 - 1e-6))
            if best is None or ll < best[0]:
                best = (ll, params, p)
        pipe = make_pipeline(name, best[1], cols, seed, resampler)
        t0 = time.perf_counter(); pipe.fit(X_tr, y_tr); t_fit = time.perf_counter() - t0
        t0 = time.perf_counter(); p_te = pipe.predict_proba(X_te)[:, 1]; t_pred = time.perf_counter() - t0
        fitted[name] = pipe
        res["members"][name] = {"params": best[1], "oof_logloss": best[0],
                                "fit_s": t_fit, "predict_s": t_pred, "n_configs": len(space)}
        res["methods"][name] = {"p_oof": best[2], "p_test": p_te}

    # ---------- ensembles over the three paper members ----------
    base = [m for m in ENSEMBLE_BASE if m in models]
    P_oof = np.column_stack([res["methods"][m]["p_oof"] for m in base])
    P_te = np.column_stack([res["methods"][m]["p_test"] for m in base])
    fs = make_feature_space(cols).fit(X_tr)
    Z_tr, Z_te = fs.transform(X_tr), fs.transform(X_te)
    t0 = time.perf_counter()
    combos = combine_all(P_oof, y_tr.values, P_te, Z_tr, Z_te, seed)
    res["combine_s"] = time.perf_counter() - t0
    for k, (po, pt, info) in combos.items():
        res["methods"][k] = {"p_oof": po, "p_test": pt, "info": info}

    # ---------- thresholds (development OOF only) ----------
    for k, v in res["methods"].items():
        v["thr_sens"] = (np.nan if k == "HardVote" else
                         sensitivity_constrained_threshold(y_tr.values, v["p_oof"], SENS_TARGET))

    # ---------- Platt recalibration of the proposed ensemble (OOF-fitted) ----------
    from sklearn.linear_model import LogisticRegression
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    pl = LogisticRegression(C=1e6, max_iter=1000).fit(lg(res["methods"]["AHEM-LC"]["p_oof"]), y_tr)
    res["methods"]["AHEM-LC (Platt)"] = {
        "p_oof": pl.predict_proba(lg(res["methods"]["AHEM-LC"]["p_oof"]))[:, 1],
        "p_test": pl.predict_proba(lg(res["methods"]["AHEM-LC"]["p_test"]))[:, 1]}
    res["methods"]["AHEM-LC (Platt)"]["thr_sens"] = sensitivity_constrained_threshold(
        y_tr.values, res["methods"]["AHEM-LC (Platt)"]["p_oof"], SENS_TARGET)

    # ---------- permutation importance of the complete proposed ensemble ----------
    if perm_importance and y_te is not None:
        lc = LocalCompetence().fit(Z_tr, P_oof, y_tr.values)

        def ens_prob(X):
            P = np.column_stack([fitted[m].predict_proba(X)[:, 1] for m in base])
            return lc.predict(fs.transform(X), P)[0]

        rng = np.random.default_rng(seed)
        y_te = np.asarray(y_te)
        base_auc = roc_auc_score(y_te, ens_prob(X_te))
        imp = {}
        for c in cols:
            drops = []
            for _ in range(perm_repeats):
                Xp = X_te.copy()
                Xp[c] = rng.permutation(Xp[c].values)
                drops.append(base_auc - roc_auc_score(y_te, ens_prob(Xp)))
            imp[c] = float(np.mean(drops))
        res["perm_importance"] = imp
        # constituent-model importances for contrast
        rf = fitted["RF"].named_steps["model"]
        names = fitted["RF"].named_steps["encode"].get_feature_names_out()
        res["rf_impurity_importance"] = dict(zip(names, rf.feature_importances_.tolist()))
    return res
