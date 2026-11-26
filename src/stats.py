"""Statistical tools (Reviewer 1 #6, #8, #12).

- corrected_resampled_ttest: Nadeau & Bengio (2003) variance correction for repeated
  k-fold CV, which accounts for the overlap (dependence) between training sets.
- delong: DeLong test for two correlated ROC AUCs on the same patients.
- mcnemar_exact: exact McNemar test on paired classifications.
- wilson: Wilson score interval for a binomial proportion (sensitivity/specificity).
- bootstrap_ci: percentile bootstrap for any metric on a hold-out set.
- holm: Holm-Bonferroni adjustment.
"""
import numpy as np
from scipy import stats


def corrected_resampled_ttest(a, b, test_train_ratio=0.25):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isnan(d)]
    J = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return float(d.mean()), np.nan, 1.0
    t = d.mean() / np.sqrt((1 / J + test_train_ratio) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(d.mean()), float(t), float(p)


def corrected_ci(x, test_train_ratio=0.25, level=0.95):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    J = len(x)
    se = np.sqrt((1 / J + test_train_ratio) * x.var(ddof=1))
    h = stats.t.ppf(0.5 + level / 2, J - 1) * se
    return x.mean() - h, x.mean() + h


def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N)
    T2[J] = T
    return T2


def delong(y, p1, p2):
    y = np.asarray(y).astype(int)
    order = np.argsort(-y, kind="stable")
    y = y[order]
    preds = np.vstack([np.asarray(p1)[order], np.asarray(p2)[order]])
    m = int(y.sum())
    n = len(y) - m
    tx = np.array([_midrank(p[:m]) for p in preds])
    ty = np.array([_midrank(p[m:]) for p in preds])
    tz = np.array([_midrank(p) for p in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return float(diff), 1.0
    z = diff / np.sqrt(var)
    return float(diff), float(2 * stats.norm.sf(abs(z)))


def mcnemar_exact(y, yhat1, yhat2):
    y = np.asarray(y)
    c1 = np.asarray(yhat1) == y
    c2 = np.asarray(yhat2) == y
    b = int((c1 & ~c2).sum())
    c = int((~c1 & c2).sum())
    if b + c == 0:
        return b, c, 1.0
    return b, c, float(stats.binomtest(b, b + c, 0.5).pvalue)


def wilson(k, n, level=0.95):
    if n == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(0.5 + level / 2)
    ph = k / n
    den = 1 + z ** 2 / n
    c = (ph + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def fast_auc(y, p):
    """Mann-Whitney ROC-AUC (ties get half credit), ~50x faster than sklearn."""
    y = np.asarray(y).astype(bool)
    r = stats.rankdata(p)
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def bootstrap_ci(y, p, fn, n_boot=2000, seed=0, level=0.95):
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    p = np.asarray(p)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if len(set(y[i])) < 2:
            continue
        vals.append(fn(y[i], p[i]))
    a = (1 - level) / 2
    return float(np.nanquantile(vals, a)), float(np.nanquantile(vals, 1 - a))


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def kendall_w(rank_matrix):
    """Kendall's coefficient of concordance; rows = raters (folds), cols = items."""
    R = np.asarray(rank_matrix, float)
    m, n = R.shape
    S = ((R.sum(0) - R.sum(0).mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))
