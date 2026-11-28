"""Dynamic-ensemble baselines, AHEM-LC component ablations, a diverse-pool AHEM-LC
variant, and adaptivity diagnostics (second-round revision).

All methods are computed from the SAME stored predictions as the main analysis:
for every outer fold, the out-of-fold (OOF) probabilities of each learner on the
development data and its probabilities on the outer test fold.  Neighbourhoods use
the same train-fitted feature space as AHEM-LC.  No outer-test label is used for any
selection: k, gamma and thresholds come from development OOF data only.

Methods (pre-specified before evaluation)
-----------------------------------------
Dynamic classifier / ensemble selection on the three AHEM members (RF, XGB, LR),
k = 7 neighbours (the usual default in the DES literature):
  OLA      overall local accuracy, select the locally most accurate member [Woods 1997]
  LCA      local class accuracy [Woods 1997]
  KNORA-E  members that classify all k neighbours correctly (k shrinks if none) [Ko 2008]
  KNORA-U  members weighted by the number of neighbours they classify correctly [Ko 2008]
AHEM-LC ablations (three members):
  LC-acc     local 0/1 accuracy instead of local Brier score
  LC-global  global (non-local) Brier weights, gamma still selected
  LC-random  random neighbourhoods of the same size (locality removed)
  LC-fixed   k = 20, gamma = 4 fixed (no data-driven selection)
Diverse pool (all seven learners: RF, XGB, LR, SVM, KNN, DT, CatBoost):
  SoftVote-7, Stacking-7, AHEM-LC-7

Usage: python -m src.dynamic
"""
import pickle

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import NearestNeighbors

from .config import OUTER_FOLDS, OUTER_REPEATS, SEED, SENS_TARGET, TAB, TEST_SIZE
from .data import CENTRES, FEATURES_11, load_d1, load_d2, load_multicentre
from .ensembles import EPS_LC, GAMMA_GRID, LC_GRID, LocalCompetence, _logit
from .metrics import all_metrics, sensitivity_constrained_threshold
from .pipeline import make_feature_space
from .stats import corrected_ci, corrected_resampled_ttest, holm

from .config import RESULTS
RAW = RESULTS / "raw"
BASE = ["RF", "XGB", "LR"]
POOL7 = ["RF", "XGB", "LR", "SVM", "KNN", "DT", "CatBoost"]
K_DES = 7


# ----------------------------------------------------------------------------- DES / DCS
def _neighbours(Z_tr, Z_te, k):
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z_tr)
    i_tr = nn.kneighbors(Z_tr, return_distance=False)[:, 1:k + 1]      # leave-self-out (development OOF)
    i_te = nn.kneighbors(Z_te, n_neighbors=k, return_distance=False)
    return i_tr, i_te


def _des(P_oof, y, P_eval, idx, method):
    correct = (P_oof >= 0.5) == y[:, None]                                # (n_dev, m)
    out = np.empty(len(P_eval))
    for i, nb in enumerate(idx):
        c = correct[nb]                                                   # (k, m)
        p = P_eval[i]
        if method == "OLA":
            acc = c.mean(0); sel = acc == acc.max(); out[i] = p[sel].mean()
        elif method == "LCA":
            pred = p >= 0.5
            acc = np.zeros(len(p))
            for m in range(len(p)):
                same = (P_oof[nb, m] >= 0.5) == pred[m]
                acc[m] = c[same, m].mean() if same.any() else 0.0
            sel = acc == acc.max(); out[i] = p[sel].mean()
        elif method == "KNORA-E":
            sel = None
            for kk in range(len(nb), 0, -1):
                s = c[:kk].all(0)
                if s.any():
                    sel = s; break
            out[i] = p[sel].mean() if sel is not None else p.mean()
        elif method == "KNORA-U":
            w = c.sum(0).astype(float)
            out[i] = (w * p).sum() / w.sum() if w.sum() > 0 else p.mean()
    return out


class LCVariant(LocalCompetence):
    """AHEM-LC with a different competence measure / neighbourhood definition."""

    def __init__(self, loss="brier", k_grid=None, gamma_grid=None, random_nb=False, seed=0):
        self.loss_type, self.k_grid, self.gamma_grid = loss, k_grid, gamma_grid
        self.random_nb, self.seed = random_nb, seed

    def fit(self, Z_train, P_oof, y, k_grid=None):
        import src.ensembles as E
        y = np.asarray(y)
        if self.random_nb:                       # destroy locality: neighbourhoods become random
            Z_train = Z_train[np.random.default_rng(self.seed).permutation(len(Z_train))]
            self._perm_y = None
        old = E.GAMMA_GRID
        if self.gamma_grid is not None:
            E.GAMMA_GRID = self.gamma_grid
        try:
            super().fit(Z_train, P_oof, y, k_grid=self.k_grid or LC_GRID)
        finally:
            E.GAMMA_GRID = old
        if self.loss_type == "acc":              # refit with 0/1 loss
            self.loss = ((P_oof >= 0.5) != y[:, None]).astype(float)
            _, idx = self.nn.kneighbors(Z_train)
            best = None
            for k in (self.k_grid or LC_GRID):
                nb = idx[:, 1:k + 1]
                for g in (self.gamma_grid or GAMMA_GRID):
                    self.gamma = g
                    p = (self._w(nb) * P_oof).sum(1)
                    ll = log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))
                    if best is None or ll < best[0] - 1e-12:
                        best = (ll, k, g)
            self.k, self.gamma = best[1], best[2]
            self.w_oof = self._w(idx[:, 1:self.k + 1]); self.p_oof = (self.w_oof * P_oof).sum(1)
        return self


def _lc(Z_tr, Z_te, P_oof, y, P_te, **kw):
    if kw.get("k_grid") == "all":
        kw["k_grid"] = [len(Z_tr) - 1]
    m = LCVariant(**kw).fit(Z_tr, P_oof, y)
    p_te, w_te = m.predict(Z_te, P_te)
    return m.p_oof, p_te, m


def combine_new(Z_tr, Z_te, Poof_all, y, Pte_all, names, seed):
    """Return {method: (p_oof, p_test)} plus diagnostics."""
    ib = [names.index(n) for n in BASE]
    i7 = [names.index(n) for n in POOL7]
    Po, Pt = Poof_all[:, ib], Pte_all[:, ib]
    out, diag = {}, {}
    i_tr, i_te = _neighbours(Z_tr, Z_te, K_DES)
    for m in ["OLA", "LCA", "KNORA-E", "KNORA-U"]:
        out[m] = (_des(Po, y, Po, i_tr, m), _des(Po, y, Pt, i_te, m))
    for name, kw in {"LC-acc": dict(loss="acc"), "LC-global": dict(k_grid="all"),
                     "LC-random": dict(random_nb=True, seed=seed),
                     "LC-fixed": dict(k_grid=[20], gamma_grid=[4.0])}.items():
        po, pt, _ = _lc(Z_tr, Z_te, Po, y, Pt, **kw)
        out[name] = (po, pt)
    P7o, P7t = Poof_all[:, i7], Pte_all[:, i7]
    out["SoftVote-7"] = (P7o.mean(1), P7t.mean(1))
    st = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(P7o), y)
    st_oof = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000), _logit(P7o), y,
                               cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]
    out["Stacking-7"] = (st_oof, st.predict_proba(_logit(P7t))[:, 1])
    po, pt, m7 = _lc(Z_tr, Z_te, P7o, y, P7t)
    out["AHEM-LC-7"] = (po, pt)
    diag["lc7_k"], diag["lc7_gamma"] = m7.k, m7.gamma
    return out, diag


# ----------------------------------------------------------------------------- data access
def _cv_splits(X, y):
    rskf = RepeatedStratifiedKFold(n_splits=OUTER_FOLDS, n_repeats=OUTER_REPEATS, random_state=SEED)
    return [(tr, te) for tr, te in rskf.split(X, y)]


def _fold_inputs(X, tr, te, f):
    names = list(f["methods"].keys())
    learners = [n for n in POOL7]
    Poof = np.column_stack([f["methods"][n]["p_oof"] for n in learners])
    Pte = np.column_stack([f["methods"][n]["p_test"] for n in learners])
    Xtr, Xte = X.iloc[tr].reset_index(drop=True), X.iloc[te].reset_index(drop=True)
    fs = make_feature_space(list(X.columns)).fit(Xtr)
    return fs.transform(Xtr), fs.transform(Xte), Poof, Pte, learners


# ----------------------------------------------------------------------------- diagnostics
def adaptivity_diagnostics(f, y_te):
    """How different are AHEM-LC and soft voting, and do the differences help?"""
    P = np.column_stack([f["methods"][n]["p_test"] for n in BASE])
    soft = P.mean(1)
    lc = f["methods"]["AHEM-LC"]["p_test"]
    w = np.asarray(f["methods"]["AHEM-LC"]["info"]["w_test"])
    err = (P >= 0.5) != y_te[:, None]
    flips = (lc >= 0.5) != (soft >= 0.5)
    lc_right = (lc >= 0.5) == y_te
    pairs = [(0, 1), (0, 2), (1, 2)]
    corr = np.mean([spearmanr(P[:, a], P[:, b])[0] for a, b in pairs])
    dis = np.mean([np.mean((P[:, a] >= .5) != (P[:, b] >= .5)) for a, b in pairs])
    return {
        "gamma": f["methods"]["AHEM-LC"]["info"]["gamma"],
        "max_weight_dev": float(np.abs(w - 1 / 3).max(1).mean()),
        "frac_dev_gt_0.1": float((np.abs(w - 1 / 3).max(1) > 0.1).mean()),
        "mean_abs_prob_change": float(np.abs(lc - soft).mean()),
        "flips": int(flips.sum()), "flips_correct": int((flips & lc_right).sum()),
        "n": len(y_te),
        "all_three_wrong": float(err.all(1).mean()), "any_wrong": float(err.any(1).mean()),
        "soft_errors": float(((soft >= .5) != y_te).mean()),
        "oracle_error": float(err.all(1).mean()),
        "member_corr": float(corr), "member_disagreement": float(dis),
        "brier_soft": float(np.mean((soft - y_te) ** 2)), "brier_lc": float(np.mean((lc - y_te) ** 2)),
    }


# ----------------------------------------------------------------------------- run
NEW = ["OLA", "LCA", "KNORA-E", "KNORA-U", "LC-acc", "LC-global", "LC-random", "LC-fixed",
       "SoftVote-7", "Stacking-7", "AHEM-LC-7"]
REF = ["LR", "RF", "XGB", "SVM", "KNN", "DT", "CatBoost", "SoftVote", "F1-W", "Stacking", "AHEM-LC"]


def _metrics_row(y, p_oof, y_oof, p, tag, method, rep, fold):
    t = sensitivity_constrained_threshold(y_oof, p_oof, SENS_TARGET)
    a = all_metrics(y, p, 0.5)
    s = all_metrics(y, p, t)
    return {"dataset": tag, "method": method, "rep": rep, "fold": fold, "roc_auc": a["roc_auc"],
            "brier": a["brier"], "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
            "balanced_accuracy": a["balanced_accuracy"], "sensitivity": a["sensitivity"],
            "specificity": a["specificity"], "sens_at_t": s["sensitivity"], "spec_at_t": s["specificity"]}


def run_cv(tag):
    X, y = load_d1() if tag == "D1" else load_d2(True)
    d = pickle.load(open(RAW / f"cv_{tag}.pkl", "rb"))
    splits = _cv_splits(X, y)
    rows, diags, lc7 = [], [], []
    for i, f in enumerate(d["folds"]):
        tr, te = splits[i]
        assert np.array_equal(np.asarray(te), np.asarray(f["test_idx"]))
        y_tr, y_te = y.iloc[tr].values, f["y_test"]
        assert np.array_equal(y_tr, f["y_oof"])
        Z_tr, Z_te, Poof, Pte, names = _fold_inputs(X, tr, te, f)
        out, dg = combine_new(Z_tr, Z_te, Poof, y_tr, Pte, names, SEED + f["rep"])
        for m, (po, pt) in out.items():
            rows.append(_metrics_row(y_te, po, y_tr, pt, tag, m, f["rep"], f["fold"]))
        for m in REF:
            v = f["methods"][m]
            rows.append(_metrics_row(y_te, v["p_oof"], y_tr, v["p_test"], tag, m, f["rep"], f["fold"]))
        diags.append({"dataset": tag, "rep": f["rep"], "fold": f["fold"], **adaptivity_diagnostics(f, y_te)})
        lc7.append({"dataset": tag, "k": dg["lc7_k"], "gamma": dg["lc7_gamma"]})
    return pd.DataFrame(rows), pd.DataFrame(diags), pd.DataFrame(lc7)


def run_external():
    mc = load_multicentre()
    E = pickle.load(open(RAW / "external.pkl", "rb"))
    rows = []
    for f in E:
        tr_c, te_c = f["train"].split("+"), f["test"]
        tr = mc[mc.centre.isin(tr_c)]; te = mc[mc.centre == te_c]
        Xtr, Xte = tr[FEATURES_11].reset_index(drop=True), te[FEATURES_11].reset_index(drop=True)
        assert np.array_equal(tr["target"].values, f["y_oof"])
        fs = make_feature_space(FEATURES_11).fit(Xtr)
        Poof = np.column_stack([f["methods"][n]["p_oof"] for n in POOL7])
        Pte = np.column_stack([f["methods"][n]["p_test"] for n in POOL7])
        out, _ = combine_new(fs.transform(Xtr), fs.transform(Xte), Poof, tr["target"].values, Pte, POOL7, SEED)
        y = f["y_test"]
        for m, (po, pt) in out.items():
            rows.append({"train": f["train"], "test": te_c, "method": m, "roc_auc": roc_auc_score(y, pt),
                         "brier": float(np.mean((pt - y) ** 2))})
        for m in REF:
            pt = f["methods"][m]["p_test"]
            rows.append({"train": f["train"], "test": te_c, "method": m, "roc_auc": roc_auc_score(y, pt),
                         "brier": float(np.mean((pt - y) ** 2))})
    return pd.DataFrame(rows)


def summarise(df, tag):
    rows = []
    for m in REF + NEW:
        s = df[(df.dataset == tag) & (df.method == m)]
        r = {"dataset": tag, "method": m}
        for k in ["roc_auc", "brier", "log_loss", "balanced_accuracy", "sens_at_t", "spec_at_t"]:
            lo, hi = corrected_ci(s[k].values)
            r[k] = f"{s[k].mean():.3f} [{lo:.3f}, {hi:.3f}]"
        rows.append(r)
    return pd.DataFrame(rows)


def tests(df, tag, target, comparators, metric="roc_auc"):
    rows = []
    a = df[(df.dataset == tag) & (df.method == target)].sort_values(["rep", "fold"])[metric].values
    for c in comparators:
        b = df[(df.dataset == tag) & (df.method == c)].sort_values(["rep", "fold"])[metric].values
        dlt = a - b
        _, t, p = corrected_resampled_ttest(a, b)
        lo, hi = corrected_ci(dlt)
        rows.append({"dataset": tag, "metric": metric, "comparison": f"{target} − {c}", "mean_diff": dlt.mean(),
                     "ci_low": lo, "ci_high": hi, "p": p, "wins": int((dlt > 0).sum()), "folds": len(dlt)})
    T = pd.DataFrame(rows)
    T["p_holm"] = holm(T.p.values)
    return T


def run():
    allf, alld, alllc = [], [], []
    for tag in ["D1", "D2"]:
        f, dg, l7 = run_cv(tag)
        allf.append(f); alld.append(dg); alllc.append(l7)
    F = pd.concat(allf); D = pd.concat(alld); L = pd.concat(alllc)
    F.to_csv(TAB / "S_dynamic_fold_level.csv", index=False)
    pd.concat([summarise(F, t) for t in ["D1", "D2"]]).to_csv(TAB / "T_dynamic_comparison.csv", index=False)
    T = []
    for tag in ["D1", "D2"]:
        T.append(tests(F, tag, "AHEM-LC", ["OLA", "LCA", "KNORA-E", "KNORA-U", "LC-acc", "LC-global", "LC-random", "LC-fixed"]))
        T.append(tests(F, tag, "AHEM-LC-7", ["LR", "RF", "XGB", "SVM", "CatBoost", "SoftVote", "Stacking", "AHEM-LC",
                                             "SoftVote-7", "Stacking-7", "KNORA-U", "KNORA-E"]))
        T.append(tests(F, tag, "AHEM-LC-7", ["LR", "RF", "XGB", "SoftVote", "Stacking", "AHEM-LC", "SoftVote-7",
                                             "Stacking-7"], metric="brier"))
        T.append(tests(F, tag, "AHEM-LC-7", ["LR", "RF", "XGB", "SoftVote", "Stacking", "AHEM-LC", "SoftVote-7",
                                             "Stacking-7"], metric="log_loss"))
    pd.concat(T).round(4).to_csv(TAB / "T_dynamic_tests.csv", index=False)
    D.to_csv(TAB / "S_adaptivity_fold_level.csv", index=False)
    g = D.groupby("dataset")
    summ = pd.DataFrame({
        "AHEM-LC gamma > 0 (folds)": g.gamma.apply(lambda x: f"{int((x > 0).sum())}/{len(x)}"),
        "mean max |w − 1/3| per patient": g.max_weight_dev.mean().round(3),
        "patients with a weight >0.1 from 1/3": (g["frac_dev_gt_0.1"].mean() * 100).round(1).astype(str) + "%",
        "mean |p(AHEM-LC) − p(soft)|": g.mean_abs_prob_change.mean().round(4),
        "decisions changed vs soft voting (t=0.5)": g.apply(lambda x: f"{x.flips.sum()} of {x.n.sum()} ({100 * x.flips.sum() / x.n.sum():.2f}%)"),
        "changed decisions that were correct": g.apply(lambda x: f"{x.flips_correct.sum()} of {x.flips.sum()}"),
        "member probability correlation (Spearman)": g.member_corr.mean().round(3),
        "member pairwise disagreement (t=0.5)": (g.member_disagreement.mean() * 100).round(1).astype(str) + "%",
        "patients misclassified by all three members": (g.all_three_wrong.mean() * 100).round(1).astype(str) + "%",
        "soft-voting error rate": (g.soft_errors.mean() * 100).round(1).astype(str) + "%",
        "Brier: soft voting / AHEM-LC": g.apply(lambda x: f"{x.brier_soft.mean():.4f} / {x.brier_lc.mean():.4f}"),
    }).T
    summ.to_csv(TAB / "T_adaptivity_diagnostics.csv")
    L.groupby("dataset").agg(k=("k", lambda x: dict(x.value_counts())), gamma=("gamma", lambda x: dict(x.value_counts()))
                             ).to_csv(TAB / "S_lc7_selections.csv")
    X = run_external()
    X.round(4).to_csv(TAB / "T_dynamic_external.csv", index=False)
    print("dynamic analysis complete")


def external_robustness():
    """Descriptive robustness across the seven external settings for EVERY method
    evaluated externally (baselines, dynamic selection and all AHEM-LC variants)."""
    parts = [pd.read_csv(TAB / "T_dynamic_external.csv")]
    for extra in ["T_diverse_external.csv", "T_optimised_external.csv"]:
        if (TAB / extra).exists():
            parts.append(pd.read_csv(TAB / extra)[["train", "test", "method", "roc_auc"]])
    X = pd.concat(parts).drop_duplicates(["train", "test", "method"])
    X = X[~X.method.str.startswith("LR-V")]                    # single-view specialists are components, not methods
    X["setting"] = X.train + " -> " + X.test
    P = X.pivot(index="method", columns="setting", values="roc_auc").dropna()
    short = P.max(0) - P
    R = pd.DataFrame({"mean ROC-AUC": P.mean(1), "mean shortfall from best": short.mean(1),
                      "worst-case shortfall": short.max(1),
                      f"mean rank (of {len(P)})": P.rank(ascending=False).mean(1)})
    R = R.sort_values("mean ROC-AUC", ascending=False).round(4)
    R.index.name = "Method"
    R.reset_index().to_csv(TAB / "T_external_robustness.csv", index=False)
    return R

if __name__ == "__main__":
    run()
