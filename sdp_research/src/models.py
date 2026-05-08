"""
models.py — Pipeline factories for Logistic Regression, Random Forest,
and Gradient Boosted Trees (XGBoost).

Uses ``imblearn.pipeline.Pipeline`` (NOT ``sklearn.pipeline.Pipeline``)
so that SMOTE is applied correctly inside cross-validation folds and
never leaks synthetic samples into the test fold.

Author: SDP Research Pipeline
"""

from __future__ import annotations

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import RANDOM_STATE


def build_lr_pipeline() -> Pipeline:
    """
    Logistic Regression pipeline.

    Steps
    -----
    1. ``StandardScaler`` — LR benefits from normalised features.
    2. ``SMOTE`` — over-sample minority class (inside CV fold only).
    3. ``LogisticRegression`` with ``class_weight='balanced'``.

    Returns
    -------
    imblearn.pipeline.Pipeline
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]
    )


def build_rf_pipeline() -> Pipeline:
    """
    Random Forest pipeline.

    Steps
    -----
    1. ``SMOTE`` — balances class distribution before fitting trees.
    2. ``RandomForestClassifier`` with ``class_weight='balanced'``.

    No scaler is needed for tree-based models.

    Returns
    -------
    imblearn.pipeline.Pipeline
    """
    return Pipeline(
        [
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "clf",
                RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def build_gbt_pipeline() -> Pipeline:
    """
    Gradient Boosted Trees pipeline (XGBoost).

    Steps
    -----
    1. ``SMOTE`` — synthetic over-sampling inside the CV fold.
    2. ``XGBClassifier`` with ``scale_pos_weight`` for further
       imbalance handling (tuned via the hyperparameter grid).

    Notes
    -----
    * ``use_label_encoder=False`` and ``eval_metric='logloss'``
      suppress deprecation warnings in modern XGBoost.
    * ``n_jobs=-1`` uses all available CPU cores.

    Returns
    -------
    imblearn.pipeline.Pipeline
    """
    return Pipeline(
        [
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "clf",
                XGBClassifier(
                    random_state=RANDOM_STATE,
                    use_label_encoder=False,
                    eval_metric="logloss",
                    n_jobs=-1,
                    verbosity=0,
                ),
            ),
        ]
    )


def build_nb_pipeline() -> Pipeline:
    """
    Gaussian Naive Bayes pipeline.

    Steps
    -----
    1. ``SMOTE`` — balances class distribution.
    2. ``GaussianNB`` — simple probabilistic classifier.

    NB is a classic baseline in SDP literature and provides a
    lower-complexity reference point for comparison.

    Returns
    -------
    imblearn.pipeline.Pipeline
    """
    return Pipeline(
        [
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", GaussianNB()),
        ]
    )


def build_svm_pipeline() -> Pipeline:
    """
    Support Vector Machine pipeline (RBF kernel).

    Steps
    -----
    1. ``StandardScaler`` — SVM is sensitive to feature scales.
    2. ``SMOTE`` — balances class distribution inside the CV fold.
    3. ``SVC`` with ``probability=True`` for probabilistic predictions
       (Platt scaling).

    Returns
    -------
    imblearn.pipeline.Pipeline
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "clf",
                SVC(
                    random_state=RANDOM_STATE,
                    probability=True,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def get_all_pipelines() -> dict[str, Pipeline]:
    """
    Return a dictionary of all model pipelines used in the study.

    Returns
    -------
    dict[str, Pipeline]
        ``{'LR': ..., 'RF': ..., 'GBT': ...}``
    """
    return {
        "LR": build_lr_pipeline(),
        "RF": build_rf_pipeline(),
        "GBT": build_gbt_pipeline(),
        "NB": build_nb_pipeline(),
        "SVM": build_svm_pipeline(),
    }
