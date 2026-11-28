"""Diverse-member AHEM-LC (feature-view specialists), second-round revision.

Motivation: the adaptivity diagnostics (src/dynamic.py) show that RF, XGB and LR err on
the same patients, which leaves local weighting nothing to exploit.  This experiment adds
SPECIALIST members, each a logistic regression trained on one clinical view of the
patient, so that members can be competent in different regions of the feature space.

Design (fixed before the experiment was run)
--------------------------------------------
Views:   V1 risk profile   age, sex, cp, trestbps, chol, fbs
         V2 exercise test  restecg, thalach, exang, oldpeak, slope
         V3 imaging        ca, thal                         (D1 only; absent in D2/external)
Specialist learner: the same LR pipeline as the main study (fold-fitted imputation,
SMOTENC, scaling/one-hot), C tuned in the SAME inner 5-fold CV by OOF log-loss.
Pool:    RF, XGB, LR (full features, from the main experiment) + the view specialists.
Methods: AHEM-LC-DV (local competence over the pool, k and gamma selected as in AHEM-LC),
         SoftVote-DV and Stacking-DV over the same pool (matched comparators).
Evaluation: the same 10 x 5 outer folds (P1) and the seven cross-institution settings (P3).
No outer-test label is used for any fitting or selection.

Usage: python -m src.diverse
"""
import pickle

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .config import INNER_FOLDS, N_JOBS, RESULTS, SEED, TAB
from .core import _oof
from .data import FEATURES_11, load_d1, load_d2, load_multicentre
from .dynamic import _cv_splits, _metrics_row, BASE
from .ensembles import LocalCompetence, _logit
from .pipeline import SEARCH_SPACE, make_feature_space, make_pipeline
from .stats import corrected_ci, corrected_resampled_ttest, holm

RAW = RESULTS / "raw"
VIEWS = {"V1": ["age", "sex", "cp", "trestbps", "chol", "fbs"],
         "V2": ["restecg", "thalach", "exang", "oldpeak", "slope"],
         "V3": ["ca", "thal"]}


def _views(columns):
    return {k: v for k, v in VIEWS.items() if all(c in columns for c in v)}


def _specialists(X_tr, y_tr, X_te, seed):
    """OOF (inner CV) and test probabilities of each view-specialist LR."""
    X_tr = X_tr.reset_index(drop=True); y_tr = pd.Series(np.asarray(y_tr))
    X_te = X_te.reset_index(drop=True)
    splits = list(StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=seed).split(X_tr, y_tr))
    out = {}
    for v, cols in _views(list(X_tr.columns)).items():
        best = None
        for params in SEARCH_SPACE["LR"]:
            pipe = make_pipeline("LR", params, cols, seed, "smotenc")
            p = _oof(pipe, X_tr[cols], y_tr, splits)
            ll = log_loss(y_tr, np.clip(p, 1e-6, 1 - 1e-6))
            if best is None or ll < best[0]:
                best = (ll, params, p)
        pipe = make_pipeline("LR", best[1], cols, seed, "smotenc").fit(X_tr[cols], y_tr)
        out[f"LR-{v}"] = (best[2], pipe.predict_proba(X_te[cols])[:, 1])
    return out


def _combine(X_tr, y_tr, X_te, base_oof, base_te, spec, seed):
    names = BASE + list(spec)
    Po = np.column_stack([base_oof[n] for n in BASE] + [spec[n][0] for n in spec])
    Pt = np.column_stack([base_te[n] for n in BASE] + [spec[n][1] for n in spec])
    fs = make_feature_space(list(X_tr.columns)).fit(X_tr)
    Z_tr, Z_te = fs.transform(X_tr.reset_index(drop=True)), fs.transform(X_te.reset_index(drop=True))
    y = np.asarray(y_tr)
    lc = LocalCompetence().fit(Z_tr, Po, y)
    p_lc, w = lc.predict(Z_te, Pt)
    st = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(Po), y)
    st_oof = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000), _logit(Po), y,
                               cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    res = {"AHEM-LC-DV": (lc.p_oof, p_lc), "SoftVote-DV": (Po.mean(1), Pt.mean(1)),
           "Stacking-DV": (st_oof, st.predict_proba(_logit(Pt))[:, 1])}
    for n in spec:
        res[n] = spec[n]
    info = {"k": lc.k, "gamma": lc.gamma, "w_mean": w.mean(0).tolist(), "names": names,
            "corr": float(np.mean([np.corrcoef(Pt[:, a], Pt[:, b])[0, 1]
                                   for a in range(Pt.shape[1]) for b in range(a + 1, Pt.shape[1])]))}
    return res, info


def _cv_fold(X, y, tr, te, f):
    seed = SEED + f["rep"]
    spec = _specialists(X.iloc[tr], y.iloc[tr], X.iloc[te], seed)
    base_oof = {n: f["methods"][n]["p_oof"] for n in BASE}
    base_te = {n: f["methods"][n]["p_test"] for n in BASE}
    res, info = _combine(X.iloc[tr], y.iloc[tr], X.iloc[te], base_oof, base_te, spec, seed)
    return f["rep"], f["fold"], res, info


REF = ["LR", "RF", "XGB", "SVM", "CatBoost", "SoftVote", "F1-W", "Stacking", "AHEM-LC"]
NEW = ["AHEM-LC-DV", "SoftVote-DV", "Stacking-DV"]


def run_cv(tag):
    X, y = load_d1() if tag == "D1" else load_d2(True)
    d = pickle.load(open(RAW / f"cv_{tag}.pkl", "rb"))
    splits = _cv_splits(X, y)
    for (tr, te), f in zip(splits, d["folds"]):
        assert np.array_equal(te, f["test_idx"])
    out = Parallel(n_jobs=N_JOBS)(delayed(_cv_fold)(X, y, tr, te, f) for (tr, te), f in zip(splits, d["folds"]))
    rows, infos = [], []
    for (tr, te), f, (rep, fold, res, info) in zip(splits, d["folds"], out):
        y_tr, y_te = y.iloc[tr].values, f["y_test"]
        for m, (po, pt) in res.items():
            rows.append(_metrics_row(y_te, po, y_tr, pt, tag, m, rep, fold))
        for m in REF:
            v = f["methods"][m]
            rows.append(_metrics_row(y_te, v["p_oof"], y_tr, v["p_test"], tag, m, rep, fold))
        infos.append({"dataset": tag, "rep": rep, "fold": fold, **{k: v for k, v in info.items() if k != "names"},
                      "pool": "+".join(info["names"])})
    return pd.DataFrame(rows), pd.DataFrame(infos)


def run_external():
    mc = load_multicentre()
    E = pickle.load(open(RAW / "external.pkl", "rb"))

    def job(f):
        tr = mc[mc.centre.isin(f["train"].split("+"))]; te = mc[mc.centre == f["test"]]
        Xtr, Xte = tr[FEATURES_11].reset_index(drop=True), te[FEATURES_11].reset_index(drop=True)
        spec = _specialists(Xtr, tr["target"].values, Xte, SEED)
        res, _ = _combine(Xtr, tr["target"].values, Xte, {n: f["methods"][n]["p_oof"] for n in BASE},
                          {n: f["methods"][n]["p_test"] for n in BASE}, spec, SEED)
        return f, res

    rows = []
    for f, res in Parallel(n_jobs=N_JOBS)(delayed(job)(f) for f in E):
        y = f["y_test"]
        for m, (_, pt) in res.items():
            rows.append({"train": f["train"], "test": f["test"], "method": m, "roc_auc": roc_auc_score(y, pt),
                         "brier": float(np.mean((pt - y) ** 2))})
        for m in REF:
            pt = f["methods"][m]["p_test"]
            rows.append({"train": f["train"], "test": f["test"], "method": m, "roc_auc": roc_auc_score(y, pt),
                         "brier": float(np.mean((pt - y) ** 2))})
    return pd.DataFrame(rows)


def run():
    F, I = zip(*[run_cv(t) for t in ["D1", "D2"]])
    F, I = pd.concat(F), pd.concat(I)
    F.to_csv(TAB / "S_diverse_fold_level.csv", index=False)
    I.to_csv(TAB / "S_diverse_selections.csv", index=False)
    rows = []
    for tag in ["D1", "D2"]:
        for m in REF + NEW + sorted(set(F.method) - set(REF) - set(NEW)):
            s = F[(F.dataset == tag) & (F.method == m)]
            if s.empty:
                continue
            r = {"dataset": tag, "method": m}
            for k in ["roc_auc", "brier", "log_loss", "balanced_accuracy"]:
                lo, hi = corrected_ci(s[k].values)
                r[k] = f"{s[k].mean():.3f} [{lo:.3f}, {hi:.3f}]"
            rows.append(r)
    pd.DataFrame(rows).to_csv(TAB / "T_diverse_comparison.csv", index=False)
    T = []
    for tag in ["D1", "D2"]:
        for metric in ["roc_auc", "brier"]:
            a = F[(F.dataset == tag) & (F.method == "AHEM-LC-DV")].sort_values(["rep", "fold"])[metric].values
            rr = []
            for c in REF + ["SoftVote-DV", "Stacking-DV"]:
                b = F[(F.dataset == tag) & (F.method == c)].sort_values(["rep", "fold"])[metric].values
                dlt = a - b; _, t, p = corrected_resampled_ttest(a, b); lo, hi = corrected_ci(dlt)
                rr.append({"dataset": tag, "metric": metric, "comparison": f"AHEM-LC-DV − {c}", "mean_diff": dlt.mean(),
                           "ci_low": lo, "ci_high": hi, "p": p, "wins": int((dlt > 0).sum()), "folds": len(dlt)})
            rr = pd.DataFrame(rr); rr["p_holm"] = holm(rr.p.values); T.append(rr)
    pd.concat(T).round(4).to_csv(TAB / "T_diverse_tests.csv", index=False)
    X = run_external()
    X.round(4).to_csv(TAB / "T_diverse_external.csv", index=False)
    print("diverse-member analysis complete")


if __name__ == "__main__":
    run()
