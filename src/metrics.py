"""Clinical and probabilistic metrics (Reviewer 1 #8)."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             matthews_corrcoef, roc_auc_score)

EPS = 1e-6


def threshold_metrics(y, p, t=0.5):
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(p) >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return dict(threshold=t, accuracy=(tp + tn) / len(y), balanced_accuracy=np.nanmean([sens, spec]),
                sensitivity=sens, specificity=spec, precision=ppv, npv=npv, f1=f1,
                fnr=1 - sens, fpr=1 - spec, mcc=matthews_corrcoef(y, yhat) if len(set(yhat)) > 1 else 0.0,
                tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def calibration_metrics(y, p, n_bins=10):
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    out = dict(brier=brier_score_loss(y, p))
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    out["ece"] = ece
    if len(set(y)) > 1:
        lg = np.log(p / (1 - p)).reshape(-1, 1)
        lr = LogisticRegression(penalty=None, max_iter=1000).fit(lg, y)
        out["cal_slope"] = float(lr.coef_[0, 0])
        # calibration-in-the-large: intercept with slope fixed at 1 (offset model)
        from scipy.optimize import minimize_scalar
        z = lg.ravel()
        nll = lambda a: -np.sum(y * (a + z) - np.log1p(np.exp(a + z)))
        out["cal_intercept"] = float(minimize_scalar(nll, bounds=(-10, 10), method="bounded").x)
    return out


def all_metrics(y, p, t=0.5):
    y = np.asarray(y).astype(int)
    m = threshold_metrics(y, p, t)
    if len(set(y)) > 1:
        m["roc_auc"] = roc_auc_score(y, p)
        m["pr_auc"] = average_precision_score(y, p)
    else:
        m["roc_auc"] = m["pr_auc"] = np.nan
    m.update(calibration_metrics(y, p))
    return m


def sensitivity_constrained_threshold(y, p, target):
    """Largest threshold whose sensitivity on (y, p) is >= target, i.e. the most
    specific operating point that still meets the pre-specified sensitivity.
    Called only with out-of-fold development predictions."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, float)
    pos = np.sort(p[y == 1])
    if len(pos) == 0:
        return 0.5
    # allow at most floor((1-target)*n_pos) positives below the threshold
    k = int(np.floor((1 - target) * len(pos) + 1e-9))
    t = pos[k]                      # p >= t keeps len(pos)-k positives
    return float(t)
