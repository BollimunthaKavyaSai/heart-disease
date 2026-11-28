"""Phase 1: dataset audit, provenance and overlap analysis (Reviewer 1 #7, Reviewer 2)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import TAB, FIG, RESULTS
from .data import (CENTRES, FEATURES_11, FEATURES_13, NUMERIC, load_uci_centre,
                   load_kaggle_raw, load_d1, load_d2)
from .plotting import style, save

OUT = RESULTS / "audit"
OUT.mkdir(exist_ok=True, parents=True)


def describe(X: pd.DataFrame, y: pd.Series, name: str) -> dict:
    return {
        "dataset": name, "rows": len(X), "features": X.shape[1],
        "positives": int(y.sum()), "negatives": int((1 - y).sum()),
        "prevalence_%": round(100 * y.mean(), 1),
        "rows_with_missing": int(X.isna().any(axis=1).sum()),
        "missing_cells": int(X.isna().sum().sum()),
        "exact_duplicate_rows": int(pd.concat([X, y], axis=1).duplicated().sum()),
    }


def match_kaggle_to_uci(k: pd.DataFrame, u: pd.DataFrame) -> pd.DataFrame:
    """For every Kaggle row, list the UCI rows that agree on all features that are
    observed in the UCI row (UCI missing = wildcard).  Raw UCI zeros are kept so the
    comparison is on the published values."""
    cols = FEATURES_11 + ["target"]
    K = k[cols].to_numpy(float)
    U = u[cols].to_numpy(float)
    obs = ~np.isnan(U)
    eq = (np.isclose(K[:, None, :], U[None, :, :]) | ~obs[None, :, :]).all(axis=2)
    exact = (np.isclose(K[:, None, :], np.nan_to_num(U, nan=-999)[None, :, :])).all(axis=2)
    rows = []
    for i in range(len(k)):
        cand = np.where(eq[i])[0]
        centres = sorted(set(u.iloc[cand]["centre"])) if len(cand) else []
        rows.append({"kaggle_row": i, "n_uci_matches": len(cand),
                     "matched_centres": "|".join(centres),
                     "exact_match_no_missing": bool(exact[i].any())})
    return pd.DataFrame(rows)


def run():
    style()
    # ---------------- summaries ----------------
    X1, y1 = load_d1()
    kraw = load_kaggle_raw()
    X2a, y2a = load_d2(deduplicate=False)
    X2, y2 = load_d2(deduplicate=True)
    summaries = [describe(X1, y1, "D1 Cleveland (UCI processed)"),
                 describe(X2a, y2a, "D2 Kaggle comprehensive (as downloaded)"),
                 describe(X2, y2, "D2 Kaggle comprehensive (de-duplicated)")]
    centres = {c: load_uci_centre(c) for c in CENTRES}
    for c, df in centres.items():
        summaries.append(describe(df[FEATURES_11], df["target"], f"UCI {c} (11 shared features)"))
    summ = pd.DataFrame(summaries)
    summ.to_csv(TAB / "T_dataset_audit.csv", index=False)

    # ---------------- missingness per feature ----------------
    miss = {}
    miss["D1 Cleveland"] = X1.isna().sum()
    miss["D2 Kaggle (dedup, zeros->missing)"] = X2.isna().sum()
    for c, df in centres.items():
        miss[f"UCI {c}"] = df[FEATURES_13].isna().sum()
    pd.DataFrame(miss).fillna("n/a").to_csv(TAB / "T_missing_values.csv")

    # ---------------- feature dictionary / mapping ----------------
    rows = []
    desc = {"age": "Age (years)", "sex": "Sex (1 male, 0 female)",
            "cp": "Chest pain type (1 typical, 2 atypical, 3 non-anginal, 4 asymptomatic)",
            "trestbps": "Resting blood pressure (mm Hg)", "chol": "Serum cholesterol (mg/dl)",
            "fbs": "Fasting blood sugar > 120 mg/dl", "restecg": "Resting ECG (0 normal, 1 ST-T abnormality, 2 LVH)",
            "thalach": "Maximum heart rate achieved", "exang": "Exercise-induced angina",
            "oldpeak": "ST depression induced by exercise", "slope": "Slope of peak exercise ST segment (1 up, 2 flat, 3 down)",
            "ca": "Number of major vessels coloured by fluoroscopy (0-3)",
            "thal": "Thallium scintigraphy (3 normal, 6 fixed, 7 reversible defect)"}
    for f in FEATURES_13:
        rows.append({"feature": f, "description": desc[f],
                     "type": "numeric" if f in NUMERIC else "categorical/binary",
                     "in_D1": "yes", "in_D2": "yes" if f in FEATURES_11 else "no",
                     "D1_unique": X1[f].nunique(),
                     "D2_unique": X2[f].nunique() if f in X2 else "-"})
    pd.DataFrame(rows).to_csv(TAB / "T_feature_dictionary.csv", index=False)

    # ---------------- provenance: Kaggle rows vs UCI centres ----------------
    u_raw = pd.concat([load_uci_centre(c, physiological_zero_as_missing=False) for c in CENTRES],
                      ignore_index=True)
    m = match_kaggle_to_uci(kraw, u_raw)
    m.to_csv(OUT / "kaggle_to_uci_matching.csv", index=False)
    prov = {
        "kaggle_rows": len(kraw),
        "kaggle_rows_matching_some_uci_row": int((m.n_uci_matches > 0).sum()),
        "kaggle_rows_matching_no_uci_row": int((m.n_uci_matches == 0).sum()),
        "matched_by_centre": m.loc[m.n_uci_matches > 0, "matched_centres"].value_counts().to_dict(),
        "kaggle_exact_duplicate_rows": int(kraw.duplicated().sum()),
        "kaggle_rows_after_dedup": int(len(kraw.drop_duplicates())),
    }
    # Overlap of D1 (Cleveland, 11 shared features) with D2 (dedup)
    d1_11 = centres["Cleveland"][FEATURES_11 + ["target"]].copy()
    raw_c = load_uci_centre("Cleveland", False)[FEATURES_11 + ["target"]]
    kd = kraw.drop_duplicates()
    ov = kd.astype(float).merge(raw_c.astype(float).drop_duplicates(), how="inner")
    prov["D1_patients_present_in_D2_dedup"] = int(len(ov))
    prov["D2_dedup_rows_not_from_cleveland"] = int(len(kd) - len(ov))
    # rows where Kaggle filled a value that is missing in UCI (undocumented imputation)
    obs_missing_in_uci = int(u_raw[FEATURES_11].isna().any(axis=1).sum())
    prov["uci_rows_with_missing_shared_features"] = obs_missing_in_uci
    prov["note"] = ("Kaggle file contains no missing values although the UCI sources do; "
                    "values were filled by an undocumented procedure (and cholesterol=0 "
                    "encodes missing). The Kaggle dataset = Cleveland + Hungary + Switzerland "
                    "+ VA + Statlog(270, a re-coded Cleveland subset).")
    (OUT / "provenance.json").write_text(json.dumps(prov, indent=2))
    pd.DataFrame([prov]).T.to_csv(TAB / "T_dataset_relationship.csv", header=["value"])

    # ---------------- figures ----------------
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.8))
    for a, (yy, t) in zip(ax, [(y1, "D1 Cleveland (n=303)"), (y2, f"D2 Kaggle de-dup (n={len(y2)})")]):
        v = yy.value_counts().sort_index()
        b = a.bar(["No disease (0)", "Disease (1)"], v.values, color=["#4C78A8", "#E45756"])
        a.bar_label(b, labels=[f"{n} ({100*n/len(yy):.1f}%)" for n in v.values])
        a.set_title(t); a.set_ylabel("Patients"); a.set_ylim(0, v.max() * 1.18)
    save(fig, "F_class_distribution")

    mc = pd.concat(centres.values())
    fig, ax = plt.subplots(figsize=(6.9, 2.9))
    mm = mc.groupby("centre")[FEATURES_13].apply(lambda d: d.isna().mean() * 100).loc[list(CENTRES)]
    im = ax.imshow(mm.values, cmap="Reds", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(FEATURES_13)), FEATURES_13, rotation=45, ha="right")
    ax.set_yticks(range(len(mm)), mm.index)
    for i in range(mm.shape[0]):
        for j in range(mm.shape[1]):
            ax.text(j, i, f"{mm.values[i, j]:.0f}", ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, label="% missing")
    ax.set_title("Missing values by centre (UCI sources; chol/BP = 0 treated as missing)")
    save(fig, "F_missingness_by_centre")

    print(summ.to_string(index=False))
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    run()
