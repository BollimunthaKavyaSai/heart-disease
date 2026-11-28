"""Optimiser-tuned AHEM-LC (third-round revision).

Two further attempts to improve AHEM-LC, fixed before they were run and evaluated with
exactly the same nested folds as every other method.  All tuning uses development data
only (out-of-fold predictions with leave-self-out neighbourhoods); each outer test fold
and each external centre is used once, for evaluation.

AHEM-LC-OPT  Optuna (TPE sampler, 60 trials per outer fold, fixed seed) minimises the
             development OOF log-loss of local-competence weighting over:
               - which members to include (any subset of >= 2 of the seven learners
                 RF, XGB, LR, SVM, KNN, DT, CatBoost and the view specialists LR-V1..V3);
               - neighbourhood size k in [5, 60];
               - adaptivity strength gamma in [0, 8];
               - floor epsilon in [1e-3, 1e-1] (log scale);
               - competence loss: Brier score or log-loss.
AHEM-LC-ALL  local-competence weighting (k, gamma selected as in AHEM-LC) over the
             full pool of ten members, without member selection.

Every baseline is compared on the same folds: the seven single learners, all static
ensembles, stacking, AHEM v1, the dynamic-selection methods and the earlier AHEM-LC
variants.  All attempts are reported, whatever their result.

Usage: python -m src.optimised
"""
import pickle
import warnings

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neighbors import NearestNeighbors

from .config import N_JOBS, RESULTS, SEED, TAB
from .data import FEATURES_11, load_d1, load_d2, load_multicentre
from .diverse import _specialists
from .dynamic import POOL7, _cv_splits, _metrics_row, combine_new
from .ensembles import LocalCompetence
from .pipeline import make_feature_space
from .stats import corrected_ci, corrected_resampled_ttest, fast_auc, holm

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
RAW = RESULTS / "raw"
N_TRIALS, K_MAX = 60, 60


def _loss(P, y, kind):
    P = np.clip(P, 1e-6, 1 - 1e-6)
    if kind == "brier":
        return (P - y[:, None]) ** 2
    return -(y[:, None] * np.log(P) + (1 - y[:, None]) * np.log(1 - P))


def _weights(L_nb, gamma, eps):
    w = (L_nb + eps) ** (-gamma)
    return w / w.sum(1, keepdims=True)


def optimise(Z_tr, Z_te, Po, Pt, y, names, seed):
    """Optuna search on development OOF data; returns (p_oof, p_test, best_params)."""
    nn = NearestNeighbors(n_neighbors=min(K_MAX + 1, len(Z_tr))).fit(Z_tr)
    idx_tr = nn.kneighbors(Z_tr, return_distance=False)[:, 1:]          # leave-self-out
    idx_te = nn.kneighbors(Z_te, n_neighbors=min(K_MAX, len(Z_tr)), return_distance=False)
    losses = {k: _loss(Po, y, k) for k in ("brier", "logloss")}

    def combine(params, idx, P):
        cols = [j for j, n in enumerate(names) if params[f"use_{n}"]]
        L = losses[params["loss"]][:, cols]
        Lnb = L[idx[:, :params["k"]]].mean(1)
        w = _weights(Lnb, params["gamma"], params["eps"])
        return (w * P[:, cols]).sum(1)

    def objective(trial):
        params = {f"use_{n}": trial.suggest_categorical(f"use_{n}", [True, False]) for n in names}
        if sum(params.values()) < 2:
            raise optuna.TrialPruned()
        params.update(k=trial.suggest_int("k", 5, K_MAX), gamma=trial.suggest_float("gamma", 0.0, 8.0),
                      eps=trial.suggest_float("eps", 1e-3, 1e-1, log=True),
                      loss=trial.suggest_categorical("loss", ["brier", "logloss"]))
        return log_loss(y, np.clip(combine(params, idx_tr, Po), 1e-6, 1 - 1e-6))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.enqueue_trial({**{f"use_{n}": n in ("RF", "XGB", "LR") for n in names},
                         "k": 20, "gamma": 4.0, "eps": 0.01, "loss": "brier"})       # start from AHEM-LC
    study.optimize(objective, n_trials=N_TRIALS)
    bp = study.best_params
    return combine(bp, idx_tr, Po), combine(bp, idx_te, Pt), bp


def _fold(X, y, tr, te, f, seed, Xcols):
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    ytr = y.iloc[tr].values if hasattr(y, "iloc") else y[tr]
    spec = _specialists(Xtr, ytr, Xte, seed)
    names = POOL7 + list(spec)
    Po = np.column_stack([f["methods"][n]["p_oof"] for n in POOL7] + [spec[n][0] for n in spec])
    Pt = np.column_stack([f["methods"][n]["p_test"] for n in POOL7] + [spec[n][1] for n in spec])
    fs = make_feature_space(Xcols).fit(Xtr)
    Z_tr, Z_te = fs.transform(Xtr), fs.transform(Xte)
    po_opt, pt_opt, bp = optimise(Z_tr, Z_te, Po, Pt, ytr, names, seed)
    lc = LocalCompetence().fit(Z_tr, Po, ytr)
    pt_all, _ = lc.predict(Z_te, Pt)
    des, _ = combine_new(Z_tr, Z_te, Po[:, :7], ytr, Pt[:, :7], POOL7, seed)   # DES baselines (3 members)
    out = {"AHEM-LC-OPT": (po_opt, pt_opt), "AHEM-LC-ALL": (lc.p_oof, pt_all)}
    for m in ["OLA", "LCA", "KNORA-E", "KNORA-U"]:
        out[m] = des[m]
    return out, bp


BASELINES = ["LR", "RF", "XGB", "SVM", "KNN", "DT", "CatBoost", "HardVote", "SoftVote", "Fixed-W", "F1-W",
             "Opt-W", "Stacking", "OLA", "LCA", "KNORA-E", "KNORA-U"]
PROPOSED = ["AHEM-LC", "AHEM-LC-OPT", "AHEM-LC-ALL"]


def run_cv(tag):
    X, y = load_d1() if tag == "D1" else load_d2(True)
    d = pickle.load(open(RAW / f"cv_{tag}.pkl", "rb"))
    splits = _cv_splits(X, y)
    res = Parallel(n_jobs=N_JOBS)(delayed(_fold)(X, y, tr, te, f, SEED + f["rep"], list(X.columns))
                                  for (tr, te), f in zip(splits, d["folds"]))
    rows, params = [], []
    for (tr, te), f, (out, bp) in zip(splits, d["folds"], res):
        ytr, yte = y.iloc[tr].values, f["y_test"]
        for m, (po, pt) in out.items():
            rows.append(_metrics_row(yte, po, ytr, pt, tag, m, f["rep"], f["fold"]))
        for m in [b for b in BASELINES if b in f["methods"]] + ["AHEM-LC"]:
            v = f["methods"][m]
            rows.append(_metrics_row(yte, v["p_oof"], ytr, v["p_test"], tag, m, f["rep"], f["fold"]))
        params.append({"dataset": tag, "rep": f["rep"], "fold": f["fold"], **bp})
    return pd.DataFrame(rows), pd.DataFrame(params)


def run_external():
    mc = load_multicentre()
    E = pickle.load(open(RAW / "external.pkl", "rb"))

    def job(f):
        tr = mc[mc.centre.isin(f["train"].split("+"))]; te = mc[mc.centre == f["test"]]
        X = pd.concat([tr[FEATURES_11], te[FEATURES_11]], ignore_index=True)
        yy = np.concatenate([tr["target"].values, te["target"].values])
        itr, ite = np.arange(len(tr)), np.arange(len(tr), len(X))
        out, _ = _fold(X, yy, itr, ite, f, SEED, FEATURES_11)
        return f, out

    sets = []
    for f, out in Parallel(n_jobs=N_JOBS)(delayed(job)(f) for f in E):
        P = {m: f["methods"][m]["p_test"] for m in BASELINES if m in f["methods"]}
        P["AHEM-LC"] = f["methods"]["AHEM-LC"]["p_test"]
        for m, (_, pt) in out.items():
            P[m] = pt
        sets.append((f["train"], f["test"], f["y_test"], P))
    return sets


def _tests(F, tag, target, metric):
    a = F[(F.dataset == tag) & (F.method == target)].sort_values(["rep", "fold"])[metric].values
    rows = []
    for c in BASELINES:
        b = F[(F.dataset == tag) & (F.method == c)].sort_values(["rep", "fold"])[metric].values
        if len(b) != len(a):
            continue
        dlt = (a - b) if metric == "roc_auc" else (b - a)            # positive = proposed better
        _, _, p = corrected_resampled_ttest(a, b)
        lo, hi = corrected_ci(dlt)
        rows.append({"dataset": tag, "metric": metric, "proposed": target, "baseline": c,
                     "improvement": dlt.mean(), "ci_low": lo, "ci_high": hi, "p": p})
    T = pd.DataFrame(rows); T["p_holm"] = holm(T.p.values)
    return T


def run(n_boot=2000):
    F, Pm = zip(*[run_cv(t) for t in ["D1", "D2"]])
    F, Pm = pd.concat(F), pd.concat(Pm)
    F.to_csv(TAB / "S_optimised_fold_level.csv", index=False)
    Pm.to_csv(TAB / "S_optimised_params.csv", index=False)
    T = pd.concat([_tests(F, t, p, m) for t in ["D1", "D2"] for p in PROPOSED for m in ["roc_auc", "brier"]])
    T.round(4).to_csv(TAB / "T_optimised_tests.csv", index=False)
    summ = []
    for tag in ["D1", "D2"]:
        for m in PROPOSED + BASELINES:
            s = F[(F.dataset == tag) & (F.method == m)]
            if s.empty:
                continue
            lo, hi = corrected_ci(s.roc_auc.values)
            summ.append({"dataset": tag, "method": m, "roc_auc": f"{s.roc_auc.mean():.3f} [{lo:.3f}, {hi:.3f}]",
                         "brier": round(s.brier.mean(), 4)})
    pd.DataFrame(summ).to_csv(TAB / "T_optimised_comparison.csv", index=False)
    # external: AUC per setting and patient-level bootstrap of the mean difference
    sets = run_external()
    ext = [{"train": a, "test": b, "method": m, "roc_auc": roc_auc_score(y, p)} for a, b, y, P in sets for m, p in P.items()]
    pd.DataFrame(ext).round(4).to_csv(TAB / "T_optimised_external.csv", index=False)
    rng = np.random.default_rng(SEED)
    rows = []
    for prop in PROPOSED:
        comps = [c for c in BASELINES if all(c in P for _, _, _, P in sets)]
        point = {c: np.mean([fast_auc(y, P[prop]) - fast_auc(y, P[c]) for _, _, y, P in sets]) for c in comps}
        boot = {c: np.zeros(n_boot) for c in comps}
        for bi in range(n_boot):
            per = {c: [] for c in comps}
            for _, _, y, P in sets:
                ix = rng.integers(0, len(y), len(y))
                if y[ix].min() == y[ix].max():
                    continue
                a = fast_auc(y[ix], P[prop][ix])
                for c in comps:
                    per[c].append(a - fast_auc(y[ix], P[c][ix]))
            for c in comps:
                boot[c][bi] = np.mean(per[c])
        for c in comps:
            lo, hi = np.percentile(boot[c], [2.5, 97.5])
            rows.append({"proposed": prop, "baseline": c, "mean external AUC difference": round(point[c], 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    pd.DataFrame(rows).to_csv(TAB / "T_optimised_external_ci.csv", index=False)
    print("optimised analysis complete")


if __name__ == "__main__":
    run()
