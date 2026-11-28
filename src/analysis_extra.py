"""Additional analyses requested by the reviewers (depth pass).

1. Cost-sensitive operating points (R1 #9): for FN:FP cost ratios r in {1, 2, 3, 5, 10},
   choose t minimising r*FN + FP on development OOF predictions, apply to the outer
   test fold; report sensitivity, specificity and normalised expected cost.
2. Decision-curve analysis (R1 #8): net benefit vs threshold probability on pooled
   out-of-sample predictions (repetition 1), against treat-all / treat-none.
3. Paired differences with corrected 95% CI (R1 #2, #12): AHEM-LC minus each
   comparator, with the smallest-effect interpretation (equivalence margin 0.02 AUC).
4. Baseline characteristics by cohort/centre (R2 dataset features).
5. Comparison bar charts with 95% CI error bars (R1 minor: figures with uncertainty).
6. Ensemble-level permutation importance vs member-level importance (R1 #11).
"""
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .analysis import COMPARATORS, cv_long, dn
from .config import RESULTS, TAB
from .data import CENTRES, FEATURES_13, NUMERIC, load_d1, load_d2, load_multicentre
from .metrics import threshold_metrics
from .plotting import PALETTE, save, style
from .stats import corrected_ci, corrected_resampled_ttest

RAW = RESULTS / "raw"
COST_RATIOS = [1, 2, 3, 5, 10]
CMP_METHODS = ["LR", "RF", "XGB", "SoftVote", "F1-W", "Stacking", "AHEM-LC"]


def cost_threshold(y, p, r):
    ts = np.unique(np.concatenate([[0.0, 1.0001], p]))
    best, bt = None, 0.5
    for t in ts:
        yh = p >= t
        c = r * np.sum((y == 1) & ~yh) + np.sum((y == 0) & yh)
        if best is None or c < best:
            best, bt = c, t
    return float(bt)


def cost_analysis(tag):
    d = pickle.load(open(RAW / f"cv_{tag}.pkl", "rb"))
    rows = []
    for f in d["folds"]:
        y, yo = f["y_test"], f["y_oof"]
        for m in CMP_METHODS:
            v = f["methods"][m]
            for r in COST_RATIOS:
                t = cost_threshold(yo, v["p_oof"], r)
                mt = threshold_metrics(y, v["p_test"], t)
                # cost per patient normalised by cost of the best trivial strategy
                cost = (r * mt["fn"] + mt["fp"]) / len(y)
                trivial = min(r * y.sum(), (1 - y).sum()) / len(y)
                rows.append({"dataset": tag, "method": m, "ratio": r, "threshold": t,
                             "sensitivity": mt["sensitivity"], "specificity": mt["specificity"],
                             "cost": cost, "relative_cost": cost / trivial})
    D = pd.DataFrame(rows)
    out = []
    for (m, r), s in D.groupby(["method", "ratio"]):
        out.append({"dataset": tag, "Method": dn(m), "FN:FP cost": f"{r}:1",
                    "threshold (median)": round(s.threshold.median(), 3),
                    "sensitivity": f"{s.sensitivity.mean():.3f} ± {s.sensitivity.std():.3f}",
                    "specificity": f"{s.specificity.mean():.3f} ± {s.specificity.std():.3f}",
                    "expected cost / patient": f"{s.cost.mean():.3f} ± {s.cost.std():.3f}",
                    "cost relative to best trivial rule": f"{s.relative_cost.mean():.3f}"})
    T = pd.DataFrame(out)
    T["_o"] = T.Method.map({dn(m): i for i, m in enumerate(CMP_METHODS)})
    T = T.sort_values(["FN:FP cost", "_o"], key=lambda c: c.str.split(":").str[0].astype(int)
                      if c.name == "FN:FP cost" else c).drop(columns="_o")
    # paired test of AHEM-LC vs others on cost
    tests = []
    for r in COST_RATIOS:
        a = D[(D.method == "AHEM-LC") & (D.ratio == r)].cost.values
        for c in [m for m in CMP_METHODS if m != "AHEM-LC"]:
            b = D[(D.method == c) & (D.ratio == r)].cost.values
            diff, t, p = corrected_resampled_ttest(a, b)
            tests.append({"dataset": tag, "ratio": f"{r}:1", "comparison": f"AHEM-LC vs {dn(c)}",
                          "mean_cost_diff": round(diff, 4), "p": round(p, 4)})
    return T, pd.DataFrame(tests)


def net_benefit(y, p, pt):
    n = len(y)
    yh = p >= pt
    tp = np.sum(yh & (y == 1)); fp = np.sum(yh & (y == 0))
    return tp / n - fp / n * pt / (1 - pt)


def dca(tag):
    d = pickle.load(open(RAW / f"cv_{tag}.pkl", "rb"))
    folds = [f for f in d["folds"] if f["rep"] == 0]
    y = np.concatenate([f["y_test"] for f in folds])
    P = {m: np.concatenate([f["methods"][m]["p_test"] for f in folds]) for m in CMP_METHODS + ["AHEM-LC (Platt)"]}
    pts = np.round(np.arange(0.05, 0.81, 0.05), 2)
    rows = []
    prev = y.mean()
    for pt in pts:
        r = {"dataset": tag, "threshold_probability": pt, "treat_all": prev - (1 - prev) * pt / (1 - pt), "treat_none": 0.0}
        for m, p in P.items():
            r[dn(m)] = net_benefit(y, p, pt)
        rows.append(r)
    T = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    ax.plot(pts, T.treat_all, color="#999", ls="--", label="Treat all")
    ax.axhline(0, color="k", lw=1, label="Treat none")
    for m in ["LR", "RF", "XGB", "SoftVote", "AHEM-LC", "AHEM-LC (Platt)"]:
        ax.plot(pts, T[dn(m)], lw=1.9 if "AHEM" in m else 1.0, color=PALETTE.get(m, "#333"), label=dn(m))
    ax.set_ylim(-0.05, max(prev, 0.05) + 0.05)
    ax.set(xlabel="Threshold probability", ylabel="Net benefit",
           title=f"{tag}: decision curves (pooled out-of-sample predictions)")
    ax.legend(fontsize=8)
    save(fig, f"F_dca_{tag}")
    return T


def paired_diffs(tag, df):
    rows = []
    for metric, op in [("roc_auc", "0.5"), ("brier", "0.5"), ("balanced_accuracy", "0.5"),
                       ("sensitivity", "0.5"), ("specificity", "sens")]:
        a = df[(df.method == "AHEM-LC") & (df.op == op)].sort_values(["rep", "fold"])[metric].values
        for c in COMPARATORS:
            if op == "sens" and c == "HardVote":
                continue
            b = df[(df.method == c) & (df.op == op)].sort_values(["rep", "fold"])[metric].values
            dlt = a - b
            lo, hi = corrected_ci(dlt)
            rows.append({"dataset": tag, "metric": metric, "operating_point": op, "comparison": f"AHEM-LC − {dn(c)}",
                         "mean_diff": round(dlt.mean(), 4), "95% CI (corrected)": f"[{lo:.4f}, {hi:.4f}]",
                         "within ±0.02": bool(lo > -0.02 and hi < 0.02) if metric == "roc_auc" else ""})
    return pd.DataFrame(rows)


def ci_barchart(tag, df):
    ms = ["LR", "RF", "XGB", "SVM", "CatBoost", "HardVote", "SoftVote", "F1-W", "Opt-W", "Stacking", "AHEM-LC"]
    mets = [("roc_auc", "ROC-AUC"), ("balanced_accuracy", "Balanced acc."), ("sensitivity", "Sensitivity"),
            ("specificity", "Specificity"), ("f1", "F1"), ("mcc", "MCC")]
    fig, axes = plt.subplots(3, 2, figsize=(6.9, 7.6))
    for ax, (k, lab) in zip(axes.ravel(), mets):
        means, los, his = [], [], []
        for m in ms:
            x = df[(df.method == m) & (df.op == "0.5")][k].values
            lo, hi = corrected_ci(x)
            means.append(x.mean()); los.append(x.mean() - lo); his.append(hi - x.mean())
        cols = [PALETTE.get(m, "#bbb") for m in ms]
        b = ax.bar(range(len(ms)), means, yerr=[los, his], color=cols, capsize=3, alpha=.9)
        for i, v in enumerate(means):
            ax.text(i, v + his[i] + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
        ax.set_xticks(range(len(ms)), [dn(m).replace(" (proposed)", "*").replace(" (AHEM v1)", "").replace(" (equal)", "")
                                       for m in ms], rotation=50, ha="right", fontsize=7.5)
        lo_lim = min(m - l for m, l in zip(means, los))
        ax.set_ylim(max(0, lo_lim - 0.08), min(1.08, max(m + h for m, h in zip(means, his)) + 0.11))
        ax.set_title(lab)
    fig.suptitle(f"{tag}: mean and corrected 95% CI over 50 outer folds (threshold 0.5); * = proposed")
    save(fig, f"F_cv_ci_bars_{tag}")


def baseline_characteristics():
    X1, y1 = load_d1()
    X2, y2 = load_d2(True)
    mc = load_multicentre()
    cohorts = {"D1 Cleveland": X1.assign(target=y1.values), "D2 Kaggle (de-dup)": X2.assign(target=y2.values)}
    for c in CENTRES:
        if c != "Cleveland":
            cohorts[f"UCI {c}"] = mc[mc.centre == c]
    rows = []
    labels = {"age": "Age, years", "trestbps": "Resting BP, mm Hg", "chol": "Cholesterol, mg/dl",
              "thalach": "Max heart rate, bpm", "oldpeak": "ST depression (oldpeak), mm", "ca": "Vessels coloured (ca)"}
    rows.append({"Characteristic": "n", **{k: str(len(v)) for k, v in cohorts.items()}})
    rows.append({"Characteristic": "Disease (angiographic), n (%)",
                 **{k: f"{int(v.target.sum())} ({100 * v.target.mean():.1f})" for k, v in cohorts.items()}})
    for f in NUMERIC:
        r = {"Characteristic": f"{labels[f]}, median [IQR]"}
        for k, v in cohorts.items():
            if f in v and v[f].notna().any():
                q = v[f].quantile([.25, .5, .75])
                r[k] = f"{q[.5]:.1f} [{q[.25]:.1f}–{q[.75]:.1f}] (miss {v[f].isna().mean() * 100:.0f}%)"
            else:
                r[k] = "not available"
        rows.append(r)
    cats = {"sex": {1: "Male"}, "fbs": {1: "Fasting glucose >120"}, "exang": {1: "Exercise angina"},
            "cp": {1: "CP typical", 2: "CP atypical", 3: "CP non-anginal", 4: "CP asymptomatic"},
            "restecg": {0: "ECG normal", 1: "ECG ST-T abnormal", 2: "ECG LVH"},
            "slope": {1: "ST slope up", 2: "ST slope flat", 3: "ST slope down"},
            "thal": {3: "Thal normal", 6: "Thal fixed defect", 7: "Thal reversible defect"}}
    for f, levels in cats.items():
        for lv, lab in levels.items():
            r = {"Characteristic": f"{lab}, %"}
            for k, v in cohorts.items():
                if f in v and v[f].notna().any():
                    r[k] = f"{100 * (v[f] == lv).sum() / v[f].notna().sum():.1f} (miss {v[f].isna().mean() * 100:.0f}%)"
                else:
                    r[k] = "not available"
            rows.append(r)
    return pd.DataFrame(rows)


def importance_comparison():
    H = pickle.load(open(RAW / "holdout.pkl", "rb"))
    out = []
    for tag in ["D1", "D2"]:
        d = pickle.load(open(RAW / f"cv_{tag}.pkl", "rb"))
        perm = pd.DataFrame([f["perm_importance"] for f in d["folds"]]).mean()
        rf = pd.DataFrame([f["rf_impurity_importance"] for f in d["folds"]]).mean()
        # aggregate one-hot columns back to original features
        # encoder ran on the imputed array, whose columns are [numeric..., categorical...]
        from .data import feature_types
        num, cat = feature_types(list(perm.index) if tag == "D2" else
                                 [c for c in FEATURES_13])
        order = num + cat
        agg = {}
        for k, v in rf.items():
            token = k.split("__", 1)[1] if "__" in k else k      # e.g. 'x5' or 'x7_2.0'
            idx = int(token.split("_")[0].lstrip("x"))
            base = order[idx]
            agg[base] = agg.get(base, 0) + v
        rf = pd.Series(agg).reindex(perm.index).fillna(0)
        T = pd.DataFrame({"dataset": tag, "feature": perm.index,
                          "AHEM-LC permutation (AUC drop)": perm.values.round(4),
                          "rank (ensemble)": perm.rank(ascending=False).astype(int).values,
                          "RF impurity (member only)": rf.values.round(4),
                          "rank (RF member)": rf.rank(ascending=False).astype(int).values})
        out.append(T.sort_values("rank (ensemble)"))
    return pd.concat(out)


def run(tags=("D1", "D2")):
    style()
    costs, ctests, dcas, diffs = [], [], [], []
    for tag in tags:
        if not (RAW / f"cv_{tag}.pkl").exists():
            continue
        T, tt = cost_analysis(tag); costs.append(T); ctests.append(tt)
        dcas.append(dca(tag))
        df, _ = cv_long(tag)
        diffs.append(paired_diffs(tag, df))
        ci_barchart(tag, df)
    pd.concat(costs).to_csv(TAB / "T_cost_sensitive.csv", index=False)
    pd.concat(ctests).to_csv(TAB / "T_cost_sensitive_tests.csv", index=False)
    pd.concat(dcas).round(4).to_csv(TAB / "T_decision_curve.csv", index=False)
    pd.concat(diffs).to_csv(TAB / "T_paired_differences.csv", index=False)
    baseline_characteristics().to_csv(TAB / "T_baseline_characteristics.csv", index=False)
    if all((RAW / f"cv_{t}.pkl").exists() for t in ("D1", "D2")):
        importance_comparison().to_csv(TAB / "T_importance_ensemble_vs_member.csv", index=False)
    print("extra analysis complete")


if __name__ == "__main__":
    run()
