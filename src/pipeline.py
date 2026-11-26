"""Leakage-free preprocessing + base learners + documented search spaces.

Every learned transformation (imputation, resampling, scaling, encoding) lives
inside an imblearn Pipeline, so it is fitted on the training partition of each
fold only.  Resampling is applied only during fit, never to validation/test data.

Order inside the pipeline (Reviewer 1 #5):
    1. impute   : median (numeric) / most-frequent (categorical), training data only
    2. resample : SMOTENC on the imputed training data (categorical columns are
                  sampled from neighbours, not interpolated)     [optional]
    3. encode   : StandardScaler (numeric) + one-hot (categorical)
    4. model
"""
from itertools import product

import numpy as np
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE, SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .data import feature_types

ENSEMBLE_BASE = ["RF", "XGB", "LR"]          # the three members used in the paper
EXTRA_BASELINES = ["SVM", "KNN", "DT", "CatBoost"]


def _grid(**kw):
    keys = list(kw)
    return [dict(zip(keys, v)) for v in product(*kw.values())]


# Documented search spaces (Reviewer 1 #12: search space, method, #configs, metric).
# Method: exhaustive grid, inner stratified 5-fold CV, selection by out-of-fold log-loss.
SEARCH_SPACE = {
    "LR": _grid(C=[0.01, 0.1, 1.0, 10.0]),
    "RF": _grid(n_estimators=[300], max_depth=[4, 7, None], min_samples_leaf=[1, 3],
                max_features=["sqrt", 0.5]),
    "XGB": _grid(n_estimators=[300], max_depth=[2, 3, 4], learning_rate=[0.03, 0.1],
                 subsample=[0.8, 1.0]),
    "SVM": _grid(C=[0.1, 1.0, 10.0], gamma=["scale", 0.01]),
    "KNN": _grid(n_neighbors=[5, 11, 21], weights=["uniform", "distance"]),
    "DT": _grid(max_depth=[3, 5, None], min_samples_leaf=[1, 5]),
    "CatBoost": _grid(iterations=[300], depth=[4], learning_rate=[0.05]),
}

# Settings reported in the original submission (used for the reproduction and the
# resampling ablation).
PAPER_PARAMS = {
    "RF": dict(n_estimators=700, max_depth=7),
    "XGB": dict(n_estimators=800, learning_rate=0.02, max_depth=3),
    "LR": dict(C=1.0),
}


def make_estimator(name, params, seed, class_weight=False):
    p = dict(params)
    if name == "LR":
        return LogisticRegression(max_iter=5000, class_weight="balanced" if class_weight else None, **p)
    if name == "RF":
        return RandomForestClassifier(random_state=seed, n_jobs=1,
                                      class_weight="balanced" if class_weight else None, **p)
    if name == "XGB":
        return XGBClassifier(random_state=seed, n_jobs=1, tree_method="hist",
                             colsample_bytree=0.8, eval_metric="logloss", verbosity=0, **p)
    if name == "SVM":
        return SVC(kernel="rbf", probability=True, random_state=seed,
                   class_weight="balanced" if class_weight else None, **p)
    if name == "KNN":
        return KNeighborsClassifier(**p)
    if name == "DT":
        return DecisionTreeClassifier(random_state=seed,
                                      class_weight="balanced" if class_weight else None, **p)
    if name == "CatBoost":
        return CatBoostClassifier(random_seed=seed, thread_count=1, verbose=0,
                                  allow_writing_files=False,
                                  auto_class_weights="Balanced" if class_weight else None, **p)
    raise ValueError(name)


def make_pipeline(name, params, columns, seed, resampler="smotenc"):
    """resampler in {'none', 'smote', 'smotenc', 'classweight'}."""
    num, cat = feature_types(columns)
    n_num, n_cat = len(num), len(cat)
    impute = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", SimpleImputer(strategy="most_frequent"), cat),
    ])
    encode = ColumnTransformer([
        ("num", StandardScaler(), list(range(n_num))),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         list(range(n_num, n_num + n_cat))),
    ])
    steps = [("impute", impute)]
    if resampler == "smotenc":
        steps.append(("resample", SMOTENC(categorical_features=list(range(n_num, n_num + n_cat)),
                                          k_neighbors=5, random_state=seed)))
    elif resampler == "smote":           # ordinary SMOTE, as in the original paper
        steps.append(("resample", SMOTE(k_neighbors=5, random_state=seed)))
    steps += [("encode", encode),
              ("model", make_estimator(name, params, seed, class_weight=resampler == "classweight"))]
    return Pipeline(steps)


def make_feature_space(columns):
    """Unsupervised transform used to define patient neighbourhoods for local
    competence (fitted on training data only)."""
    num, cat = feature_types(columns)
    from sklearn.pipeline import Pipeline as SkPipe
    return ColumnTransformer([
        ("num", SkPipe([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
        ("cat", SkPipe([("i", SimpleImputer(strategy="most_frequent")),
                        ("o", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
