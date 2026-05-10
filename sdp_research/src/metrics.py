"""
metrics.py — Evaluation metric computation for software defect prediction.

Every function accepts ``(y_true, y_pred)`` or ``(y_true, y_proba)``
and returns a scalar.  ``compute_all_metrics`` is the single entry point
used by experiment scripts to produce result rows.

Author: SDP Research Pipeline
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import RANDOM_STATE

logger = logging.getLogger(__name__)


# ==============================================================================
# Individual metrics
# ==============================================================================


def compute_auc_roc(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Area Under the ROC Curve.

    Parameters
    ----------
    y_true : array-like of shape (n,)
    y_proba : array-like of shape (n,)
        Probability of the positive (defective) class.

    Returns
    -------
    float
        AUC-ROC, or ``np.nan`` if only one class is present.
    """
    if len(np.unique(y_true)) < 2:
        logger.warning("AUC-ROC undefined (single class in y_true).")
        return np.nan
    return float(roc_auc_score(y_true, y_proba))


def compute_auc_pr(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """
    Area Under the Precision–Recall Curve (Average Precision).

    This is the **primary** metric for the study because it is robust
    to class imbalance — a prevalent issue in SDP datasets.

    Parameters
    ----------
    y_true : array-like of shape (n,)
    y_proba : array-like of shape (n,)

    Returns
    -------
    float
    """
    if len(np.unique(y_true)) < 2:
        logger.warning("AUC-PR undefined (single class in y_true).")
        return np.nan
    return float(average_precision_score(y_true, y_proba))


def compute_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """F1 score for the positive (defective) class."""
    return float(f1_score(y_true, y_pred, zero_division=0))


def compute_mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Matthews Correlation Coefficient."""
    return float(matthews_corrcoef(y_true, y_pred))


def compute_precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Precision for the positive (defective) class."""
    return float(precision_score(y_true, y_pred, zero_division=0))


def compute_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Recall (sensitivity) for the positive (defective) class."""
    return float(recall_score(y_true, y_pred, zero_division=0))


def compute_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Balanced accuracy (average of recall per class)."""
    return float(balanced_accuracy_score(y_true, y_pred))


# ==============================================================================
# Effort-aware metric
# ==============================================================================


def compute_popt_at_20pct(
    y_true: pd.Series,
    y_proba: np.ndarray,
    loc_values: Optional[pd.Series],
) -> float:
    """
    Effort-aware ``Popt@20%`` (Kamei et al. 2013; Mende & Koschke 2009).

    ``Popt`` measures how close the model's bug-discovery curve, when
    inspecting the cheapest-effort 20% of code, gets to the **oracle**
    curve (perfect ranking by bug-density) relative to the **worst**
    curve (LOC-ascending order, no defect signal).

    Definition
    ----------
    Let ``A_M``, ``A_O``, ``A_W`` denote the area under each curve in
    ``[0, 0.2]`` of cumulative LOC.  Then
    ``Popt@20% = (A_M - A_W) / (A_O - A_W)``, clipped to ``[0, 1]``.

    A score of 1 means the model matches the oracle on the 20%-effort
    budget; 0 means the model is no better than ranking by file size.

    Returns
    -------
    float
        Popt in ``[0, 1]``, or ``np.nan`` if LOC is unavailable / the
        denominator collapses (no positives, all-equal LOC).
    """
    if loc_values is None or loc_values.empty:
        return np.nan
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_proba, dtype=float)
    loc = np.asarray(loc_values, dtype=float)
    if y.sum() == 0 or loc.sum() == 0:
        return np.nan

    def _curve(order: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # Always anchor the curves at (0, 0) so the trapezoid integral
        # over the (0, 0.20] window is well-defined for short prefixes.
        c_loc = np.concatenate(([0.0], np.cumsum(loc[order]) / loc.sum()))
        c_bug = np.concatenate(([0.0], np.cumsum(y[order]) / y.sum()))
        mask = c_loc <= 0.20 + 1e-12
        if mask.sum() < 2:
            return c_loc[:2], c_bug[:2]
        return c_loc[mask], c_bug[mask]

    a_model, b_model = _curve(np.argsort(-p, kind="stable"))
    a_oracle, b_oracle = _curve(
        np.argsort(-(y / np.maximum(loc, 1e-9)), kind="stable")
    )
    a_worst, b_worst = _curve(np.argsort(loc, kind="stable"))

    # ``np.trapz`` was removed in NumPy 2.0 in favour of ``np.trapezoid``.
    # Use whichever is present so the code works on both NumPy 1.x and 2.x.
    _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    auc = lambda x, fx: float(_trap(fx, x))  # noqa: E731
    num = auc(a_model, b_model) - auc(a_worst, b_worst)
    den = auc(a_oracle, b_oracle) - auc(a_worst, b_worst)
    if den <= 0:
        return np.nan
    return float(np.clip(num / den, 0.0, 1.0))


def compute_recall_at_20pct_loc(
    y_true: pd.Series,
    y_proba: np.ndarray,
    loc_values: Optional[pd.Series],
) -> float:
    """
    Effort-aware Recall@20%LOC.

    Procedure
    ---------
    1. Rank modules by descending predicted probability.
    2. Walk down the list, accumulating LOC.
    3. Stop when cumulative LOC ≥ 20 % of total LOC.
    4. Return: (bugs found so far) / (total bugs).

    Parameters
    ----------
    y_true : pd.Series
        Binary ground-truth labels.
    y_proba : np.ndarray
        Predicted probability of being defective.
    loc_values : pd.Series or None
        Lines-of-code for each module.  If ``None``, returns ``np.nan``.

    Returns
    -------
    float
    """
    if loc_values is None or loc_values.empty:
        logger.debug("LOC values not available — Recall@20%%LOC = NaN.")
        return np.nan

    # Align indices
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    loc = np.asarray(loc_values, dtype=float)

    if loc.sum() == 0:
        return np.nan

    # Sort by descending probability
    order = np.argsort(-y_proba)
    y_sorted = y_true[order]
    loc_sorted = loc[order]

    cumulative_loc = np.cumsum(loc_sorted)
    threshold = 0.20 * loc.sum()

    # Index where we cross the 20 % LOC budget
    idx = np.searchsorted(cumulative_loc, threshold, side="right")
    idx = min(idx, len(y_sorted))  # safety

    bugs_found = y_sorted[:idx].sum()
    total_bugs = y_true.sum()
    if total_bugs == 0:
        return np.nan

    return float(bugs_found / total_bugs)


# ==============================================================================
# Aggregate helper
# ==============================================================================


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    loc_values: Optional[pd.Series] = None,
) -> dict[str, float]:
    """
    Compute every evaluation metric in one call.

    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
        Hard predictions (0/1).
    y_proba : array-like
        Probability of the positive class.
    loc_values : pd.Series, optional
        Lines-of-code per module (for Recall@20%LOC).

    Returns
    -------
    dict[str, float]
        Keys: ``auc_roc``, ``auc_pr``, ``f1``, ``mcc``, ``precision``,
        ``recall``, ``balanced_accuracy``, ``recall_at_20pct_loc``,
        ``popt_at_20pct``.
    """
    return {
        "auc_roc": compute_auc_roc(y_true, y_proba),
        "auc_pr": compute_auc_pr(y_true, y_proba),
        "f1": compute_f1(y_true, y_pred),
        "mcc": compute_mcc(y_true, y_pred),
        "precision": compute_precision(y_true, y_pred),
        "recall": compute_recall(y_true, y_pred),
        "balanced_accuracy": compute_balanced_accuracy(y_true, y_pred),
        "recall_at_20pct_loc": compute_recall_at_20pct_loc(
            y_true, y_proba, loc_values
        ),
        "popt_at_20pct": compute_popt_at_20pct(
            y_true, y_proba, loc_values
        ),
    }


# ==============================================================================
# Dummy baseline
# ==============================================================================


def dummy_baseline_metrics(
    y_true: np.ndarray,
    loc_values: Optional[pd.Series] = None,
) -> dict[str, float]:
    """
    Metrics for a ``DummyClassifier(strategy='stratified')``.

    Every real model must exceed these values to be considered useful.

    Parameters
    ----------
    y_true : array-like
    loc_values : pd.Series, optional

    Returns
    -------
    dict[str, float]
        Same keys as ``compute_all_metrics``.
    """
    y_true = np.asarray(y_true)
    dummy = DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)
    # Fit on y itself (dummy doesn't use X)
    X_dummy = np.zeros((len(y_true), 1))
    dummy.fit(X_dummy, y_true)
    y_pred = dummy.predict(X_dummy)
    y_proba = dummy.predict_proba(X_dummy)[:, 1]
    return compute_all_metrics(y_true, y_pred, y_proba, loc_values)
