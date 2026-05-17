"""
models.py — Pipeline factories for Logistic Regression, Random Forest,
and Gradient Boosted Trees (XGBoost).

Uses ``imblearn.pipeline.Pipeline`` (NOT ``sklearn.pipeline.Pipeline``)
so that SMOTE is applied correctly inside cross-validation folds and
never leaks synthetic samples into the test fold.

Cross-platform notes
--------------------
* ``MODEL_THREADS`` (env var ``SDP_MODEL_THREADS``) controls the number
  of threads each individual estimator may use.  When the outer
  ``GridSearchCV`` already sets ``n_jobs=-1``, leaving the inner
  estimator unbounded causes oversubscription on macOS Apple Silicon
  and degrades runtime by 2–4×.  Default = 1.
* ``XGB_DEVICE`` (env var ``SDP_XGB_DEVICE``) defaults to ``"cpu"``.
  XGBoost has no Metal/MPS backend, so on Apple Silicon CPU is the
  only option.  Set to ``"cuda"`` only on a NVIDIA host.

Author: SDP Research Pipeline
"""

from __future__ import annotations

import os

# macOS Apple Silicon libomp ordering: xgboost links Homebrew's libomp,
# torch ships its own. If xgboost loads first and torch is later used
# (TabPFN/MLP on MPS), the duplicate-libomp conflict segfaults during
# numerical ops. Pre-importing torch when a torch-using baseline is
# enabled forces torch's libomp into memory first.
if (
    os.environ.get("SDP_ENABLE_TABPFN", "0") == "1"
    or os.environ.get("SDP_ENABLE_MLP", "0") == "1"
):
    try:
        import torch  # noqa: F401 -- load torch's libomp before xgboost's
    except ImportError:
        pass

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from src.config import RANDOM_STATE

MODEL_THREADS = int(os.environ.get("SDP_MODEL_THREADS", "1"))
XGB_DEVICE = os.environ.get("SDP_XGB_DEVICE", "cpu").lower()
XGB_TREE_METHOD = os.environ.get("SDP_XGB_TREE_METHOD", "hist")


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
                    n_jobs=MODEL_THREADS,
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
    * ``eval_metric='logloss'`` is set explicitly to silence the
      deprecation warning emitted by XGBoost ≥ 2.0.
    * ``tree_method='hist'`` is the modern, fastest, deterministic
      histogram-based learner.  On a 10-core M-series CPU it is
      typically 2–3× faster than the legacy ``'exact'`` method.
    * ``device`` is set from the ``SDP_XGB_DEVICE`` env var.  Apple
      Silicon must use ``'cpu'`` (no Metal/MPS backend exists for
      XGBoost as of v3.x).
    * ``n_jobs=MODEL_THREADS`` (default 1) avoids oversubscription
      because the surrounding ``GridSearchCV`` is already running with
      ``n_jobs=-1``.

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
                    eval_metric="logloss",
                    tree_method=XGB_TREE_METHOD,
                    device=XGB_DEVICE,
                    n_jobs=MODEL_THREADS,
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

    The five lightweight classifiers (LR, RF, GBT, NB, SVM) are always
    enabled.  Two optional GPU-accelerated baselines extend the matrix
    when their feature flag is set:

    * ``SDP_ENABLE_MLP=1``    — adds the PyTorch-MPS MLP from
      ``models_dl.py`` (requires ``torch``).
    * ``SDP_ENABLE_TABPFN=1`` — adds the TabPFN v2 foundation model
      from ``models_tabpfn.py`` (requires ``tabpfn``).

    Returns
    -------
    dict[str, Pipeline]
    """
    pipes: dict[str, Pipeline] = {
        "LR": build_lr_pipeline(),
        "RF": build_rf_pipeline(),
        "GBT": build_gbt_pipeline(),
        "NB": build_nb_pipeline(),
        "SVM": build_svm_pipeline(),
    }
    if os.environ.get("SDP_ENABLE_MLP", "0") == "1":
        from src.models_dl import build_mlp_pipeline
        pipes["MLP"] = build_mlp_pipeline()
    if os.environ.get("SDP_ENABLE_TABPFN", "0") == "1":
        from src.models_tabpfn import build_tabpfn_pipeline
        pipes["TabPFN"] = build_tabpfn_pipeline()
    return pipes
