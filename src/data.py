"""Dataset loading and harmonisation.

Dataset 1 (D1): UCI Cleveland, processed.cleveland.data (303 patients, 13 features).
Dataset 2 (D2): Kaggle "Heart Disease Dataset (Comprehensive)",
                heart_statlog_cleveland_hungary_final.csv (1190 rows, 11 features).
                The audit shows D2 is a concatenation of the four UCI centres plus
                the Statlog subset of Cleveland, so it contains exact duplicates and
                every D1 patient.  The de-duplicated version (918 rows) is used.
External centres: UCI processed Hungarian (Budapest), Switzerland (Zurich/Basel),
                VA Long Beach.  Used for genuine cross-institution validation.

Target: UCI 'num' (0-4) is mapped to 0 = no disease (num == 0), 1 = disease (num > 0).
"""
import numpy as np
import pandas as pd

from .config import UCI_DIR, KAGGLE_CSV

UCI_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

FEATURES_13 = UCI_COLS[:-1]
# The 11 features shared by all sources (no 'ca', no 'thal').
FEATURES_11 = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
               "thalach", "exang", "oldpeak", "slope"]

# Feature types from the UCI data dictionary (heart-disease.names).
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]

KAGGLE_RENAME = {
    "age": "age", "sex": "sex", "chest pain type": "cp", "resting bp s": "trestbps",
    "cholesterol": "chol", "fasting blood sugar": "fbs", "resting ecg": "restecg",
    "max heart rate": "thalach", "exercise angina": "exang", "oldpeak": "oldpeak",
    "ST slope": "slope", "target": "target",
}

CENTRES = {
    "Cleveland": "processed.cleveland.data",
    "Hungary": "processed.hungarian.data",
    "Switzerland": "processed.switzerland.data",
    "VA": "processed.va.data",
}


def load_uci_centre(name: str, physiological_zero_as_missing: bool = True) -> pd.DataFrame:
    df = pd.read_csv(UCI_DIR / CENTRES[name], header=None, names=UCI_COLS,
                     na_values="?")
    df = df.apply(pd.to_numeric, errors="coerce")
    if physiological_zero_as_missing:
        # Serum cholesterol = 0 and resting BP = 0 are physiologically impossible
        # and encode "not measured" (all Switzerland cholesterol values are 0).
        df.loc[df["chol"] == 0, "chol"] = np.nan
        df.loc[df["trestbps"] == 0, "trestbps"] = np.nan
    df["target"] = (df["num"] > 0).astype(int)
    df["centre"] = name
    return df.drop(columns="num")


def load_d1() -> tuple[pd.DataFrame, pd.Series]:
    """Cleveland, 303 x 13.  Missing values ('?' in ca/thal) kept as NaN and
    imputed inside each training fold only."""
    df = load_uci_centre("Cleveland")
    return df[FEATURES_13].copy(), df["target"].copy()


def load_kaggle_raw() -> pd.DataFrame:
    df = pd.read_csv(KAGGLE_CSV).rename(columns=KAGGLE_RENAME)
    return df


def load_d2(deduplicate: bool = True) -> tuple[pd.DataFrame, pd.Series]:
    """Kaggle comprehensive dataset, 11 features.  Zero cholesterol / BP and the
    single invalid ST-slope value 0 are set to missing.  Exact duplicate rows are
    removed (keep first) when deduplicate=True."""
    df = load_kaggle_raw()
    if deduplicate:
        df = df.drop_duplicates().reset_index(drop=True)
    df = df.astype(float)
    df.loc[df["chol"] == 0, "chol"] = np.nan
    df.loc[df["trestbps"] == 0, "trestbps"] = np.nan
    df.loc[df["slope"] == 0, "slope"] = np.nan
    y = df["target"].astype(int)
    return df[FEATURES_11].copy(), y


def load_multicentre() -> pd.DataFrame:
    """All four UCI centres with the 11 shared features + target + centre."""
    return pd.concat([load_uci_centre(c) for c in CENTRES], ignore_index=True)


def feature_types(columns) -> tuple[list[str], list[str]]:
    num = [c for c in columns if c in NUMERIC]
    cat = [c for c in columns if c in CATEGORICAL]
    return num, cat
