"""Ensemble combination strategies (Reviewer 1 #1, #3, #4).

All weights / meta-models / thresholds are estimated from OUT-OF-FOLD (OOF)
predictions of the development (training) partition.  Test labels are never seen.

Members: RF, XGB, LR (as in the paper).  Notation: P_oof (n_train x 3),
P_test (n_test x 3), y_train.

Strategies
----------
HardVote          majority of thresholded member votes.
SoftVote          uniform probability average (w = 1/3).
Fixed-W           pre-specified non-uniform weights RF .5 / XGB .3 / LR .2 (a priori).
Acc-W, Prec-W, Rec-W, F1-W, AUC-W
                  w_i proportional to the member's OOF metric (weighting ablation).
                  F1-W is the original AHEM, now computed leakage-free (AHEM v1).
Opt-W             convex weights minimising OOF log-loss (simplex grid, step .05).
Stacking          logistic-regression meta-learner on OOF logits.
AHEM-LC           proposed: patient-level adaptive weights from local competence.
                  For a patient x, find its k nearest development patients in the
                  (train-fitted) feature space; member i's local loss is its mean OOF
                  Brier score on those neighbours; w_i(x) ∝ 1 / (local loss + eps).
                  w_i(x) ∝ (local loss + eps)^(-gamma).  Weights therefore differ per
                  patient: members that are locally more reliable in that region of
                  feature space dominate.  k in {10, 20, 40} and the adaptivity strength
                  gamma in {0, 1, 2, 4} are selected by OOF log-loss using leave-self-out
                  neighbourhoods; gamma = 0 recovers uniform soft voting, so the
                  development data decide how adaptive the ensemble should be.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

EPS_LC = 0.01
FIXED_W = np.array([0.5, 0.3, 0.2])   # RF, XGB, LR
LC_GRID = [10, 20, 40]
GAMMA_GRID = [0.0, 1.0, 2.0, 4.0]


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def metric_weights(P_oof, y, metric):
    fn = {"Acc": lambda yy, pp: accuracy_score(yy, pp >= .5),
          "Prec": lambda yy, pp: precision_score(yy, pp >= .5, zero_division=0),
          "Rec": lambda yy, pp: recall_score(yy, pp >= .5),
          "F1": lambda yy, pp: f1_score(yy, pp >= .5),
          "AUC": roc_auc_score}[metric]
    s = np.array([fn(y, P_oof[:, j]) for j in range(P_oof.shape[1])])
    return s / s.sum(), s


def simplex_grid(m=3, step=0.05):
    n = int(round(1 / step))
    out = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            out.append([i, j, n - i - j])
    return np.array(out, float) / n


def opt_weights(P_oof, y):
    W = simplex_grid()
    losses = [log_loss(y, np.clip(P_oof @ w, 1e-6, 1 - 1e-6)) for w in W]
    return W[int(np.argmin(losses))]


class Stacker:
    def fit(self, P_oof, y):
        self.m = LogisticRegression(C=1.0, max_iter=1000).fit(_logit(P_oof), y)
        return self

    def predict(self, P):
        return self.m.predict_proba(_logit(P))[:, 1]


class LocalCompetence:
    """Patient-level adaptive weighting (AHEM-LC)."""

    def fit(self, Z_train, P_oof, y, k_grid=LC_GRID):
        self.Z, self.P, self.y = Z_train, P_oof, np.asarray(y)
        self.loss = (P_oof - self.y[:, None]) ** 2          # per-member OOF Brier per patient
        kmax = max(k_grid) + 1
        self.nn = NearestNeighbors(n_neighbors=min(kmax, len(Z_train))).fit(Z_train)
        _, idx = self.nn.kneighbors(Z_train)                 # first neighbour = self
        best = None
        for k in k_grid:
            nb = idx[:, 1:k + 1]
            for g in GAMMA_GRID:
                self.gamma = g
                w = self._w(nb)
                p = (w * P_oof).sum(1)
                ll = log_loss(self.y, np.clip(p, 1e-6, 1 - 1e-6))
                if best is None or ll < best[0] - 1e-12:
                    best = (ll, k, g)
        self.k, self.gamma = best[1], best[2]
        nb = idx[:, 1:self.k + 1]
        self.w_oof = self._w(nb)
        self.p_oof = (self.w_oof * P_oof).sum(1)
        return self

    def _w(self, nb):
        L = self.loss[nb].mean(axis=1)                       # (n, members)
        w = (L + EPS_LC) ** (-self.gamma)
        return w / w.sum(1, keepdims=True)

    def weights(self, Z):
        _, idx = self.nn.kneighbors(Z, n_neighbors=self.k)
        return self._w(idx)

    def predict(self, Z, P):
        w = self.weights(Z)
        return (w * P).sum(1), w


def combine_all(P_oof, y_tr, P_te, Z_tr, Z_te, seed):
    """Return {method: (p_oof, p_test, info)}.  p_oof is used only for threshold
    selection / calibration on development data."""
    out = {}
    hv = lambda P: (P >= 0.5).mean(1)
    out["HardVote"] = (hv(P_oof), hv(P_te), {})
    out["SoftVote"] = (P_oof.mean(1), P_te.mean(1), {"w": [1 / 3] * 3})
    out["Fixed-W"] = (P_oof @ FIXED_W, P_te @ FIXED_W, {"w": FIXED_W.tolist()})
    for mtr in ["Acc", "Prec", "Rec", "F1", "AUC"]:
        w, s = metric_weights(P_oof, y_tr, mtr)
        out[f"{mtr}-W"] = (P_oof @ w, P_te @ w, {"w": w.tolist(), "score": s.tolist()})
    w = opt_weights(P_oof, y_tr)
    out["Opt-W"] = (P_oof @ w, P_te @ w, {"w": w.tolist()})
    st = Stacker().fit(P_oof, y_tr)
    # OOF stacking predictions for threshold selection (meta-model cross-fitted)
    st_oof = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000), _logit(P_oof), y_tr,
                               cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                               method="predict_proba")[:, 1]
    out["Stacking"] = (st_oof, st.predict(P_te), {"coef": st.m.coef_.ravel().tolist(),
                                                   "intercept": float(st.m.intercept_[0])})
    lc = LocalCompetence().fit(Z_tr, P_oof, y_tr)
    p_te, w_te = lc.predict(Z_te, P_te)
    out["AHEM-LC"] = (lc.p_oof, p_te, {"k": lc.k, "gamma": lc.gamma, "w_test": w_te, "w_test_mean": w_te.mean(0).tolist(),
                                        "w_test_sd": w_te.std(0).tolist()})
    return out
