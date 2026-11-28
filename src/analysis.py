"""Turn raw experiment outputs into every table and figure of the revision.

Usage: python -m src.analysis
"""
import json
import pickle
import platform
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_curve, roc_auc_score,
                             roc_curve)

from .config import FIG, N_BOOT, RESULTS, SENS_TARGET, TAB
from .data import CENTRES
from .metrics import all_metrics, threshold_metrics
from .plotting import PALETTE, save, style
from .stats import (bootstrap_ci, corrected_ci, corrected_resampled_ttest, delong, holm,
                    kendall_w, mcnemar_exact, wilson, fast_auc)

RAW = RESULTS / "raw"
SINGLE = ["LR", "RF", "XGB", "SVM", "KNN", "DT", "CatBoost"]
ENS = ["HardVote", "SoftVote", "Fixed-W", "F1-W", "Opt-W", "Stacking", "AHEM-LC"]
ABL = ["SoftVote", "Acc-W", "Prec-W", "Rec-W", "F1-W", "AUC-W", "Opt-W", "Fixed-W", "AHEM-LC"]
MAIN = SINGLE + ENS
DISPLAY = {"F1-W": "F1-W (AHEM v1)", "AHEM-LC": "AHEM-LC (proposed)", "SoftVote": "SoftVote (equal)"}
KEY = ["roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity",
       "precision", "npv", "f1", "mcc", "fnr", "brier", "ece"]
COMPARATORS = ["RF", "XGB", "LR", "SoftVote", "F1-W", "Opt-W", "Stacking", "HardVote"]


def dn(m):
    return DISPLAY.get(m, m)


def fmt(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


# --------------------------------------------------------------------------- CV
def cv_long(tag):
    d = pickle.load(open(RAW / f"cv_{tag}.pkl", "rb"))
    rows = []
    for f in d["folds"]:
        for m, v in f["methods"].items():
            base = all_metrics(f["y_test"], v["p_test"], 0.5)   # threshold-free parts reused
            for op, t in [("0.5", 0.5), ("sens", v["thr_sens"])]:
                if op == "sens" and (t is None or np.isnan(t)):
                    continue
                r = dict(base)
                if op != "0.5":
                    r.update(threshold_metrics(f["y_test"], v["p_test"], t))
                r.update(method=m, op=op, rep=f["rep"], fold=f["fold"])
                # inner OOF AUC (development) for overfitting check
                if op == "0.5" and len(set(f["y_oof"])) > 1 and len(v["p_oof"]) == len(f["y_oof"]):
                    r["oof_auc"] = roc_auc_score(f["y_oof"], v["p_oof"])
                rows.append(r)
    return pd.DataFrame(rows), d


def summarise(df, methods, op, metrics=KEY):
    out = []
    for m in methods:
        s = df[(df.method == m) & (df.op == op)]
        if s.empty:
            continue
        row = {"Method": dn(m)}
        for k in metrics:
            row[k] = fmt(s[k].mean(), s[k].std(ddof=1))
        out.append(row)
    return pd.DataFrame(out)


def summarise_ci(df, methods, op, metrics=("roc_auc", "balanced_accuracy", "sensitivity", "specificity", "f1", "mcc")):
    out = []
    for m in methods:
        s = df[(df.method == m) & (df.op == op)]
        row = {"Method": dn(m)}
        for k in metrics:
            lo, hi = corrected_ci(s[k].values)
            row[k] = f"{s[k].mean():.3f} [{lo:.3f}, {hi:.3f}]"
        out.append(row)
    return pd.DataFrame(out)


def cv_tests(df, tag):
    rows = []
    families = [("roc_auc", "0.5"), ("brier", "0.5"), ("balanced_accuracy", "0.5"), ("mcc", "0.5"),
                ("sensitivity", "0.5"), ("specificity", "sens"), ("balanced_accuracy", "sens")]
    for metric, op in families:
        a = df[(df.method == "AHEM-LC") & (df.op == op)].sort_values(["rep", "fold"])[metric].values
        fam = []
        for c in COMPARATORS:
            if op == "sens" and c == "HardVote":
                continue
            b = df[(df.method == c) & (df.op == op)].sort_values(["rep", "fold"])[metric].values
            diff, t, p = corrected_resampled_ttest(a, b)
            fam.append({"dataset": tag, "metric": metric, "operating_point": op,
                        "comparison": f"AHEM-LC vs {dn(c)}", "mean_diff": diff, "t": t, "p": p})
        adj = holm([r["p"] for r in fam])
        for r, pa in zip(fam, adj):
            r["p_holm"] = pa
        rows += fam
    return pd.DataFrame(rows)


def cv_weights(d, tag):
    rows, lc = [], []
    for f in d["folds"]:
        i = f["methods"]["F1-W"]["info"]
        rows.append({"RF_F1": i["score"][0], "XGB_F1": i["score"][1], "LR_F1": i["score"][2],
                     "w_RF": i["w"][0], "w_XGB": i["w"][1], "w_LR": i["w"][2],
                     **{f"opt_{k}": v for k, v in zip(["RF", "XGB", "LR"], f["methods"]["Opt-W"]["info"]["w"])}})
        li = f["methods"]["AHEM-LC"]["info"]
        w = np.asarray(li["w_test"])
        lc.append({"k": li["k"], "gamma": li["gamma"], "w_RF_mean": w[:, 0].mean(), "w_XGB_mean": w[:, 1].mean(),
                   "w_LR_mean": w[:, 2].mean(), "w_RF_min": w[:, 0].min(), "w_RF_max": w[:, 0].max(),
                   "w_LR_min": w[:, 2].min(), "w_LR_max": w[:, 2].max(),
                   "per_patient_sd": w.std(0).mean()})
    W = pd.DataFrame(rows)
    L = pd.DataFrame(lc)
    summ = pd.DataFrame({
        "Quantity": ["OOF F1 (RF / XGB / LR)", "F1-W weights (RF / XGB / LR)", "Opt-W weights (RF / XGB / LR)",
                     "AHEM-LC selected k (counts)", "AHEM-LC selected gamma (counts)",
                     "AHEM-LC mean per-patient weight (RF / XGB / LR)",
                     "AHEM-LC per-patient weight range RF [min, max] (mean over folds)",
                     "AHEM-LC per-patient weight range LR [min, max] (mean over folds)",
                     "AHEM-LC within-fold SD of per-patient weights"],
        tag: [" / ".join(fmt(W[c].mean(), W[c].std()) for c in ["RF_F1", "XGB_F1", "LR_F1"]),
              " / ".join(fmt(W[c].mean(), W[c].std()) for c in ["w_RF", "w_XGB", "w_LR"]),
              " / ".join(fmt(W[c].mean(), W[c].std(), 2) for c in ["opt_RF", "opt_XGB", "opt_LR"]),
              str(dict(Counter(L.k))), str(dict(Counter(L.gamma))),
              " / ".join(fmt(L[c].mean(), L[c].std()) for c in ["w_RF_mean", "w_XGB_mean", "w_LR_mean"]),
              f"[{L.w_RF_min.mean():.3f}, {L.w_RF_max.mean():.3f}]",
              f"[{L.w_LR_min.mean():.3f}, {L.w_LR_max.mean():.3f}]",
              f"{L.per_patient_sd.mean():.3f}"]})
    return summ, W, L


def cv_hparams(d, tag):
    rows = []
    for m in SINGLE:
        c = Counter(json.dumps(f["members"][m]["params"], sort_keys=True) for f in d["folds"])
        top, n = c.most_common(1)[0]
        rows.append({"dataset": tag, "model": m, "configs_searched": d["folds"][0]["members"][m]["n_configs"],
                     "most_selected_config": top, "selected_in_folds": f"{n}/{len(d['folds'])}"})
    return pd.DataFrame(rows)


def cv_timing(d, tag):
    rows = []
    for m in SINGLE:
        fs = np.array([f["members"][m]["fit_s"] for f in d["folds"]])
        ps = np.array([f["members"][m]["predict_s"] for f in d["folds"]])
        nt = np.array([len(f["y_test"]) for f in d["folds"]])
        rows.append({"dataset": tag, "model": m, "fit_s": fmt(fs.mean(), fs.std()),
                     "predict_ms_per_patient": fmt(1000 * (ps / nt).mean(), 1000 * (ps / nt).std())})
    base = np.array([sum(f["members"][m]["fit_s"] for m in ["RF", "XGB", "LR"]) for f in d["folds"]])
    comb = np.array([f["combine_s"] for f in d["folds"]])
    rows.append({"dataset": tag, "model": "Ensemble members total (RF+XGB+LR)", "fit_s": fmt(base.mean(), base.std()),
                 "predict_ms_per_patient": ""})
    rows.append({"dataset": tag, "model": "All combiners incl. AHEM-LC fitting (on OOF)",
                 "fit_s": fmt(comb.mean(), comb.std()), "predict_ms_per_patient": ""})
    return pd.DataFrame(rows)


def cv_importance(d, tag, style_fig=True):
    P = pd.DataFrame([f["perm_importance"] for f in d["folds"]])
    ranks = P.rank(axis=1, ascending=False)
    W = kendall_w(ranks.values)
    t = pd.DataFrame({"feature": P.columns, "mean_auc_drop": P.mean().values, "sd": P.std().values,
                      "mean_rank": ranks.mean().values,
                      "top3_frequency": (ranks <= 3).mean().values}).sort_values("mean_auc_drop", ascending=False)
    t["dataset"] = tag
    t["kendall_W"] = W
    fig, ax = plt.subplots(figsize=(5.6, 0.26 * len(t) + 1.0))
    tt = t.iloc[::-1]
    ax.barh(tt.feature, tt.mean_auc_drop, xerr=tt.sd, color="#E15759", alpha=.85, capsize=3)
    for i, (v, s) in enumerate(zip(tt.mean_auc_drop, tt.sd)):
        ax.text(max(v + s, 0) + 0.002, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_xlabel("Mean drop in ROC-AUC when permuted (± SD, 50 outer folds)")
    ax.set_title(f"{tag}: permutation importance, complete AHEM-LC ensemble (Kendall's W = {W:.2f})")
    save(fig, f"F_importance_{tag}")
    return t


def cv_figures(df, d, tag):
    # --- distribution of AUC and balanced accuracy over 50 outer folds
    ms = ["LR", "RF", "XGB", "CatBoost", "SVM", "SoftVote", "F1-W", "Opt-W", "Stacking", "AHEM-LC"]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.4))
    for ax, k in zip(axes, ["roc_auc", "balanced_accuracy"]):
        data = [df[(df.method == m) & (df.op == "0.5")][k].values for m in ms]
        bp = ax.boxplot(data, patch_artist=True, showmeans=True, meanprops=dict(marker="D", markerfacecolor="k", markersize=3), flierprops=dict(markersize=3))
        for patch, m in zip(bp["boxes"], ms):
            patch.set_facecolor(PALETTE.get(m, "#ccc")); patch.set_alpha(.75)
        ax.set_xticks(range(1, len(ms) + 1), [dn(m).replace(" (proposed)", "*").replace(" (AHEM v1)", "") for m in ms],
                      rotation=40, ha="right")
        ax.set_ylabel({"roc_auc": "ROC-AUC", "balanced_accuracy": "Balanced accuracy (t = 0.5)"}[k])
        for i, x in enumerate(data):
            ax.text(i + 1, ax.get_ylim()[0] if False else np.max(x) + 0.004, f"{np.mean(x):.3f}", ha="center", fontsize=6.5, rotation=90, va="bottom")
    fig.suptitle(f"{tag}: 10 x 5-fold nested CV (50 outer test folds); * = proposed")
    save(fig, f"F_cv_distribution_{tag}")

    # --- pooled out-of-sample predictions of repetition 0 (each patient exactly once)
    folds = [f for f in d["folds"] if f["rep"] == 0]
    y = np.concatenate([f["y_test"] for f in folds])
    pooled = {m: np.concatenate([f["methods"][m]["p_test"] for f in folds]) for m in folds[0]["methods"]}
    curves(y, pooled, f"{tag} (pooled outer-fold predictions, repetition 1)", f"cv_{tag}")


def curves(y, pooled, title, name):
    ms = ["LR", "RF", "XGB", "SoftVote", "Stacking", "F1-W", "AHEM-LC"]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 3.2))
    for m in ms:
        p = pooled[m]
        fpr, tpr, _ = roc_curve(y, p)
        lw = 2.0 if m == "AHEM-LC" else 1.0
        axes[0].plot(fpr, tpr, lw=lw, color=PALETTE.get(m), label=f"{dn(m)}: {roc_auc_score(y, p):.3f}")
        pr, rc, _ = precision_recall_curve(y, p)
        from sklearn.metrics import average_precision_score
        axes[1].plot(rc, pr, lw=lw, color=PALETTE.get(m), label=f"{dn(m)}: {average_precision_score(y, p):.3f}")
    for m in ["LR", "RF", "XGB", "AHEM-LC", "AHEM-LC (Platt)"]:
        fr, mp = calibration_curve(y, pooled[m], n_bins=8, strategy="quantile")
        cm = all_metrics(y, pooled[m])
        axes[2].plot(mp, fr, marker="o", ms=3, lw=1.8 if "AHEM" in m else 1.0, color=PALETTE.get(m, "#555"),
                     label=f"{dn(m)}: {cm['brier']:.3f} / {cm['cal_slope']:.2f}")
    axes[0].plot([0, 1], [0, 1], "k:", lw=1); axes[2].plot([0, 1], [0, 1], "k:", lw=1)
    axes[0].set(xlabel="1 − specificity", ylabel="Sensitivity", title="ROC (legend: AUC)")
    axes[1].axhline(y.mean(), color="k", ls=":", lw=1)
    axes[1].set(xlabel="Recall (sensitivity)", ylabel="Precision (PPV)", title="Precision–recall (legend: AP)")
    axes[2].set(xlabel="Mean predicted probability", ylabel="Observed frequency", title="Calibration (Brier / slope)")
    for a in axes:
        a.set_aspect("equal", adjustable="box"); a.set_xlim(-0.02, 1.02); a.set_ylim(-0.02, 1.02)
        a.title.set_fontsize(8.5)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=7, handlelength=1.5)
    fig.suptitle(title)
    save(fig, f"F_curves_{name}")


# ---------------------------------------------------------------------- hold-out
def holdout_tables(H, tag):
    r = H[tag]
    y = r["y_test"]
    rows, cms = [], {}
    for m in MAIN + ["AHEM-LC (Platt)"]:
        v = r["methods"][m]
        auc_ci = bootstrap_ci(y, v["p_test"], fast_auc, N_BOOT)
        for op, t in [("0.5", 0.5), (f"sens>={SENS_TARGET:.2f} (OOF)", v["thr_sens"])]:
            if t is None or np.isnan(t):
                continue
            mt = all_metrics(y, v["p_test"], t)
            se = wilson(mt["tp"], mt["tp"] + mt["fn"])
            sp = wilson(mt["tn"], mt["tn"] + mt["fp"])
            acc_ci = bootstrap_ci(y, v["p_test"], lambda a, b: ((b >= t) == a).mean(), N_BOOT)
            rows.append({"dataset": tag, "Method": dn(m), "threshold_rule": op, "threshold": round(t, 3),
                         "Accuracy [95% CI]": f"{mt['accuracy']:.3f} [{acc_ci[0]:.3f}, {acc_ci[1]:.3f}]",
                         "Sensitivity [Wilson 95% CI]": f"{mt['sensitivity']:.3f} [{se[0]:.3f}, {se[1]:.3f}]",
                         "Specificity [Wilson 95% CI]": f"{mt['specificity']:.3f} [{sp[0]:.3f}, {sp[1]:.3f}]",
                         "PPV": round(mt["precision"], 3), "NPV": round(mt["npv"], 3), "F1": round(mt["f1"], 3),
                         "MCC": round(mt["mcc"], 3),
                         "ROC-AUC [95% CI]": f"{mt['roc_auc']:.3f} [{auc_ci[0]:.3f}, {auc_ci[1]:.3f}]",
                         "Brier": round(mt["brier"], 3), "TP": mt["tp"], "FN": mt["fn"], "TN": mt["tn"], "FP": mt["fp"]})
            cms[(m, op)] = (mt["tn"], mt["fp"], mt["fn"], mt["tp"])
    T = pd.DataFrame(rows)
    # paired tests vs proposed
    tests = []
    pa = r["methods"]["AHEM-LC"]["p_test"]
    for c in COMPARATORS:
        pc = r["methods"][c]["p_test"]
        dauc, p_d = delong(y, pa, pc) if c != "HardVote" else (np.nan, np.nan)
        b, cc, p_m = mcnemar_exact(y, pa >= .5, pc >= .5)
        tests.append({"dataset": tag, "comparison": f"AHEM-LC vs {dn(c)}", "AUC_diff": dauc, "DeLong_p": p_d,
                      "McNemar_b(only AHEM correct)": b, "McNemar_c(only comparator correct)": cc, "McNemar_p": p_m})
    return T, pd.DataFrame(tests), cms


def confusion_figure(cms, tag, n):
    sel = [("RF", "0.5"), ("XGB", "0.5"), ("LR", "0.5"), ("SoftVote", "0.5"), ("Stacking", "0.5"),
           ("F1-W", "0.5"), ("AHEM-LC", "0.5"), ("AHEM-LC", f"sens>={SENS_TARGET:.2f} (OOF)")]
    fig, axes = plt.subplots(2, 4, figsize=(6.9, 4.4))
    for ax, key in zip(axes.ravel(), sel):
        tn, fp, fn, tp = cms[key]
        M = np.array([[tn, fp], [fn, tp]])
        ax.imshow(M, cmap="Blues", vmin=0, vmax=M.max() * 1.3)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{M[i, j]}\n({100 * M[i, j] / M[i].sum():.1f}%)", ha="center", va="center", fontsize=7.5)
        ax.set_xticks([0, 1], ["Pred 0", "Pred 1"]); ax.set_yticks([0, 1], ["True 0", "True 1"])
        lbl = dn(key[0]).replace(" (proposed)", "").replace(" (equal)", "") + ("\n(sensitivity-constrained t)" if key[1] != "0.5" else "\n(t = 0.5)")
        ax.set_title(lbl, fontsize=7.5)
    fig.suptitle(f"{tag} locked hold-out test set (n = {n}); row percentages")
    save(fig, f"F_confusion_{tag}")


def threshold_analysis(H, tag):
    r = H[tag]
    v = r["methods"]["AHEM-LC"]
    grid = np.round(np.arange(0.1, 0.91, 0.1), 2)
    rows = []
    for part, yy, pp in [("development OOF", r["y_oof"], v["p_oof"]), ("hold-out test", r["y_test"], v["p_test"])]:
        for t in grid:
            m = threshold_metrics(yy, pp, t)
            rows.append({"dataset": tag, "partition": part, "threshold": t, "sensitivity": m["sensitivity"],
                         "specificity": m["specificity"], "fnr": m["fnr"], "precision": m["precision"],
                         "f1": m["f1"], "FN": m["fn"], "FP": m["fp"]})
    T = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 3.0), sharey=True)
    for ax, part in zip(axes, ["development OOF", "hold-out test"]):
        yy, pp = (r["y_oof"], v["p_oof"]) if part.startswith("dev") else (r["y_test"], v["p_test"])
        ts = np.linspace(0.02, 0.98, 97)
        ms = [threshold_metrics(yy, pp, t) for t in ts]
        for k, c in [("sensitivity", "#C21E25"), ("specificity", "#4C78A8"), ("precision", "#59A14F"),
                     ("f1", "#F28E2B"), ("fnr", "#888")]:
            ax.plot(ts, [m[k] for m in ms], color=c, lw=1.4, label=k.upper() if k in ("f1", "fnr") else k.capitalize())
        ax.axvline(0.5, color="k", ls=":", lw=1)
        ax.axvline(v["thr_sens"], color="#C21E25", ls="--", lw=1.4, label=f"OOF-selected t = {v['thr_sens']:.2f}")
        ax.set(xlabel="Decision threshold", title=f"{tag}: AHEM-LC, {part}")
    axes[0].set_ylabel("Metric value"); axes[1].legend(loc="center right", fontsize=7)
    save(fig, f"F_threshold_{tag}")
    return T


def fn_analysis(H, tag):
    r = H[tag]
    X = r["X_test"]
    y = r["y_test"]
    v = r["methods"]["AHEM-LC"]
    rows = []
    for op, t in [("0.5", 0.5), ("OOF sens-constrained", v["thr_sens"])]:
        yhat = v["p_test"] >= t
        fn = (y == 1) & ~yhat
        tp = (y == 1) & yhat
        rows.append({"dataset": tag, "threshold_rule": op, "threshold": round(t, 3), "n_FN": int(fn.sum()),
                     "FNR": fn.sum() / (y == 1).sum(), "FN_probabilities": np.round(v["p_test"][fn], 3).tolist()})
    prof = pd.DataFrame({"FN (t=0.5) median": X[(y == 1) & (v["p_test"] < .5)].median(),
                         "TP (t=0.5) median": X[(y == 1) & (v["p_test"] >= .5)].median(),
                         "TN (t=0.5) median": X[(y == 0) & (v["p_test"] < .5)].median()})
    return pd.DataFrame(rows), prof


# ---------------------------------------------------------------------- external
def external_table(E):
    rows = []
    for r in E:
        y = r["y_test"]
        for m in ["LR", "RF", "XGB", "SoftVote", "F1-W", "Stacking", "AHEM-LC", "AHEM-LC (Platt)"]:
            v = r["methods"][m]
            ci = bootstrap_ci(y, v["p_test"], fast_auc, N_BOOT)
            for op, t in [("0.5", 0.5), ("sens (OOF)", v["thr_sens"])]:
                mt = all_metrics(y, v["p_test"], t)
                se = wilson(mt["tp"], mt["tp"] + mt["fn"]); sp = wilson(mt["tn"], mt["tn"] + mt["fp"])
                rows.append({"train": r["train"], "test": r["test"], "n_test": len(y), "prevalence": round(y.mean(), 3),
                             "Method": dn(m), "threshold_rule": op, "threshold": round(t, 3),
                             "ROC-AUC [95% CI]": f"{mt['roc_auc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]",
                             "Sensitivity [95% CI]": f"{mt['sensitivity']:.3f} [{se[0]:.3f}, {se[1]:.3f}]",
                             "Specificity [95% CI]": f"{mt['specificity']:.3f} [{sp[0]:.3f}, {sp[1]:.3f}]",
                             "Balanced acc": round(mt["balanced_accuracy"], 3), "Brier": round(mt["brier"], 3),
                             "Cal. intercept": round(mt.get("cal_intercept", np.nan), 2),
                             "Cal. slope": round(mt.get("cal_slope", np.nan), 2),
                             "auc": mt["roc_auc"]})
    return pd.DataFrame(rows)


def external_figure(T):
    sub = T[(T.threshold_rule == "0.5")]
    tests = sub[["train", "test"]].drop_duplicates().values.tolist()
    ms = ["LR", "RF", "XGB", "SoftVote (equal)", "Stacking", "AHEM-LC (proposed)"]
    fig, ax = plt.subplots(figsize=(6.9, 3.3))
    w = 0.13
    for i, m in enumerate(ms):
        vals = [sub[(sub.train == a) & (sub.test == b) & (sub.Method == m)].auc.values[0] for a, b in tests]
        key = {"SoftVote (equal)": "SoftVote", "AHEM-LC (proposed)": "AHEM-LC"}.get(m, m)
        bars = ax.bar(np.arange(len(tests)) + (i - 2.5) * w, vals, w, label=m, color=PALETTE.get(key))
        if m.startswith("AHEM"):
            ax.bar_label(bars, fmt="%.2f", fontsize=6.5, padding=1)
    labels = [f"{'Cleveland' if a == 'Cleveland' else 'Other 3'}\n→ {b}" for a, b in tests]
    ax.set_xticks(range(len(tests)), labels, fontsize=7.5)
    ax.set_ylabel("ROC-AUC on external centre"); ax.set_ylim(0.5, 1.0)
    ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    ax.set_title("Cross-institution validation (11 shared features; no patient overlap)", pad=32)
    save(fig, "F_external_auc")


# ---------------------------------------------------------------------- original
def original_figure():
    D = pd.read_csv(RESULTS / "original_pipeline_100_splits.csv")
    s42 = D[D.seed == 42].iloc[0]
    fig, ax = plt.subplots(figsize=(5.4, 3.1))
    ax.hist(D.AHEM_original_acc, bins=np.arange(0.70, 1.0, 1 / 61), color="#9ecae1", edgecolor="w")
    ax.axvline(s42.AHEM_original_acc, color="#C21E25", lw=2,
               label=f"seed 42 split used in submission: {s42.AHEM_original_acc:.3f}")
    ax.axvline(D.AHEM_original_acc.mean(), color="k", ls="--",
               label=f"mean over 100 splits: {D.AHEM_original_acc.mean():.3f} ± {D.AHEM_original_acc.std():.3f}")
    pct = (D.AHEM_original_acc < s42.AHEM_original_acc).mean() * 100
    ax.set(xlabel="Test accuracy (original pipeline, 61 test patients)", ylabel="Number of splits",
           title=f"Split-to-split variability (seed 42 is above {pct:.0f}% of splits)")
    ax.legend(fontsize=7)
    save(fig, "F_original_split_variability")
    summ = D.drop(columns="seed").agg(["mean", "std", "min", "max"]).T
    summ["seed42"] = s42.drop("seed")
    summ["seed42_percentile"] = [(D[c] < s42[c]).mean() * 100 for c in summ.index]
    return summ


# ---------------------------------------------------------------------- resampling
def resampling_table():
    rows = []
    for tag in ["D1", "D2"]:
        for rs in ["none", "smote", "smotenc", "classweight"]:
            p = RAW / f"cv_resampling_{tag}_{rs}.pkl"
            if not p.exists():
                continue
            df, _ = cv_long(f"resampling_{tag}_{rs}")
            for m in ["RF", "XGB", "LR", "SoftVote", "F1-W"]:
                s = df[(df.method == m) & (df.op == "0.5")]
                rows.append({"dataset": tag, "imbalance_handling": rs, "Method": dn(m),
                             "ROC-AUC": fmt(s.roc_auc.mean(), s.roc_auc.std()),
                             "Balanced acc": fmt(s.balanced_accuracy.mean(), s.balanced_accuracy.std()),
                             "Sensitivity": fmt(s.sensitivity.mean(), s.sensitivity.std()),
                             "Specificity": fmt(s.specificity.mean(), s.specificity.std()),
                             "F1": fmt(s.f1.mean(), s.f1.std()), "Brier": fmt(s.brier.mean(), s.brier.std())})
    return pd.DataFrame(rows)


def environment():
    import sklearn, xgboost, imblearn, catboost, scipy
    try:
        import subprocess
        cpu = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True).stdout.split("\n")[1].strip()
    except Exception:
        cpu = platform.processor()
    return {"python": platform.python_version(), "os": platform.platform(), "cpu": cpu,
            "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
            "imbalanced-learn": imblearn.__version__, "catboost": catboost.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
            "threads_per_model": 1}


def run():
    style()
    out = {}
    tests, weights, hps, times, imps = [], [], [], [], []
    for tag in ["D1", "D2"]:
        if not (RAW / f"cv_{tag}.pkl").exists():
            continue
        df, d = cv_long(tag)
        df.to_csv(TAB / f"S_cv_fold_level_{tag}.csv", index=False)
        summarise(df, MAIN, "0.5").to_csv(TAB / f"T_cv_main_{tag}_t05.csv", index=False)
        summarise(df, [m for m in MAIN if m != "HardVote"], "sens").to_csv(TAB / f"T_cv_main_{tag}_sens.csv", index=False)
        summarise_ci(df, MAIN, "0.5").to_csv(TAB / f"T_cv_ci_{tag}_t05.csv", index=False)
        summarise_ci(df, [m for m in MAIN if m != "HardVote"], "sens").to_csv(TAB / f"T_cv_ci_{tag}_sens.csv", index=False)
        summarise(df, ABL, "0.5", ["roc_auc", "balanced_accuracy", "sensitivity", "specificity", "f1", "fnr", "brier"]
                  ).to_csv(TAB / f"T_weight_ablation_{tag}.csv", index=False)
        # overfitting check: development OOF AUC vs outer-test AUC
        g = df[df.op == "0.5"].groupby("method")[["oof_auc", "roc_auc"]].mean().loc[MAIN]
        g.rename(columns={"oof_auc": "inner_OOF_AUC", "roc_auc": "outer_test_AUC"}).round(3).to_csv(
            TAB / f"T_overfit_check_{tag}.csv")
        tests.append(cv_tests(df, tag))
        s, W, L = cv_weights(d, tag); weights.append(s.set_index("Quantity"))
        W.to_csv(TAB / f"S_weights_per_fold_{tag}.csv", index=False); L.to_csv(TAB / f"S_lc_per_fold_{tag}.csv", index=False)
        hps.append(cv_hparams(d, tag)); times.append(cv_timing(d, tag)); imps.append(cv_importance(d, tag))
        cv_figures(df, d, tag)
        # weight-distribution figure (patient-level adaptivity)
        f0 = [f for f in d["folds"] if f["rep"] == 0]
        w = np.vstack([np.asarray(f["methods"]["AHEM-LC"]["info"]["w_test"]) for f in f0])
        fig, ax = plt.subplots(figsize=(5.2, 3.0))
        for j, m in enumerate(["RF", "XGB", "LR"]):
            ax.hist(w[:, j], bins=30, alpha=.6, color=PALETTE[m], label=f"{m} (mean {w[:, j].mean():.3f})")
        ax.axvline(1 / 3, color="k", ls=":", label="uniform 1/3")
        ax.set(xlabel="Per-patient weight assigned by AHEM-LC", ylabel="Patients",
               title=f"{tag}: patient-level adaptive weights (repetition 1)")
        ax.legend(fontsize=7)
        save(fig, f"F_lc_weights_{tag}")
        out[tag] = df
    if tests:
        pd.concat(tests).round(4).to_csv(TAB / "T_cv_statistical_tests.csv", index=False)
        pd.concat(weights, axis=1).to_csv(TAB / "T_ensemble_weights.csv")
        pd.concat(hps).to_csv(TAB / "T_selected_hyperparameters.csv", index=False)
        pd.concat(times).to_csv(TAB / "T_runtime.csv", index=False)
        pd.concat(imps).round(4).to_csv(TAB / "T_permutation_importance.csv", index=False)

    if (RAW / "holdout.pkl").exists():
        H = pickle.load(open(RAW / "holdout.pkl", "rb"))
        Ts, Ps, Th, Fn, Pr = [], [], [], [], []
        for tag in H:
            T, P, cms = holdout_tables(H, tag)
            Ts.append(T); Ps.append(P)
            confusion_figure(cms, tag, len(H[tag]["y_test"]))
            Th.append(threshold_analysis(H, tag))
            f, prof = fn_analysis(H, tag); Fn.append(f); prof.round(2).to_csv(TAB / f"T_fn_profile_{tag}.csv")
            curves(H[tag]["y_test"], {m: v["p_test"] for m, v in H[tag]["methods"].items()},
                   f"{tag}: locked hold-out test set (n = {len(H[tag]['y_test'])})", f"holdout_{tag}")
        pd.concat(Ts).to_csv(TAB / "T_holdout_all.csv", index=False)
        pd.concat(Ps).round(4).to_csv(TAB / "T_holdout_paired_tests.csv", index=False)
        pd.concat(Th).round(3).to_csv(TAB / "T_threshold_grid.csv", index=False)
        pd.concat(Fn).to_csv(TAB / "T_false_negatives.csv", index=False)
        pd.DataFrame([{"tag": t, **{k: json.dumps(v["params"]) for k, v in H[t]["members"].items()}} for t in H]
                     ).to_csv(TAB / "T_holdout_selected_hyperparameters.csv", index=False)
        hw = []
        for t in H:
            i = H[t]["methods"]["F1-W"]["info"]; li = H[t]["methods"]["AHEM-LC"]["info"]
            hw.append({"dataset": t, "OOF_F1_RF": i["score"][0], "OOF_F1_XGB": i["score"][1], "OOF_F1_LR": i["score"][2],
                       "w_RF": i["w"][0], "w_XGB": i["w"][1], "w_LR": i["w"][2],
                       "LC_k": li["k"], "LC_gamma": li["gamma"],
                       "LC_mean_w": np.round(li["w_test_mean"], 3).tolist(), "LC_sd_w": np.round(li["w_test_sd"], 3).tolist(),
                       "Stacking_coef": np.round(H[t]["methods"]["Stacking"]["info"]["coef"], 3).tolist(),
                       "thr_AHEM_LC": H[t]["methods"]["AHEM-LC"]["thr_sens"]})
        pd.DataFrame(hw).round(4).to_csv(TAB / "T_holdout_weights.csv", index=False)

    if (RAW / "external.pkl").exists():
        T = external_table(pickle.load(open(RAW / "external.pkl", "rb")))
        T.drop(columns="auc").to_csv(TAB / "T_external_validation.csv", index=False)
        external_figure(T)
    if (RESULTS / "original_pipeline_100_splits.csv").exists():
        original_figure().round(4).to_csv(TAB / "T_original_pipeline_variability.csv")
    R = resampling_table()
    if len(R):
        R.to_csv(TAB / "T_resampling_ablation.csv", index=False)
        rows = []
        for tag in ["D1", "D2"]:
            base, _ = cv_long(f"resampling_{tag}_smotenc")
            for rs in ["none", "smote", "classweight"]:
                o, _ = cv_long(f"resampling_{tag}_{rs}")
                for m in ["F1-W", "SoftVote", "RF", "LR"]:
                    for k in ["roc_auc", "balanced_accuracy", "sensitivity", "specificity", "brier"]:
                        a = base[(base.method == m) & (base.op == "0.5")].sort_values(["rep", "fold"])[k].values
                        b = o[(o.method == m) & (o.op == "0.5")].sort_values(["rep", "fold"])[k].values
                        d, t, p = corrected_resampled_ttest(a, b)
                        rows.append({"dataset": tag, "method": dn(m), "comparison": f"SMOTENC − {rs}",
                                     "metric": k, "mean_diff": round(d, 4), "p": round(p, 4)})
        pd.DataFrame(rows).to_csv(TAB / "T_resampling_tests.csv", index=False)
    (TAB / "environment.json").write_text(json.dumps(environment(), indent=2))
    print("analysis complete")


if __name__ == "__main__":
    run()
