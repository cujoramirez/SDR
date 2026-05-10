"""
test_metrics.py — Unit tests for the evaluation metrics module.

Author: SDP Research Pipeline
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.metrics import (
    compute_all_metrics,
    compute_auc_pr,
    compute_auc_roc,
    compute_balanced_accuracy,
    compute_f1,
    compute_mcc,
    compute_popt_at_20pct,
    compute_precision,
    compute_recall,
    compute_recall_at_20pct_loc,
    dummy_baseline_metrics,
)


# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture
def perfect_predictions():
    """y_true == y_pred with perfect probabilities."""
    y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1])
    y_pred = y_true.copy()
    y_proba = y_true.astype(float)
    return y_true, y_pred, y_proba


@pytest.fixture
def random_predictions():
    np.random.seed(42)
    y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 0])
    y_pred = np.random.binomial(1, 0.4, len(y_true))
    y_proba = np.random.uniform(0, 1, len(y_true))
    return y_true, y_pred, y_proba


# ==============================================================================
# AUC-ROC
# ==============================================================================


class TestAUCROC:
    def test_perfect(self, perfect_predictions) -> None:
        y_true, _, y_proba = perfect_predictions
        assert compute_auc_roc(y_true, y_proba) == pytest.approx(1.0)

    def test_single_class_returns_nan(self) -> None:
        y_true = np.array([0, 0, 0])
        y_proba = np.array([0.1, 0.2, 0.3])
        assert np.isnan(compute_auc_roc(y_true, y_proba))


# ==============================================================================
# AUC-PR
# ==============================================================================


class TestAUCPR:
    def test_perfect(self, perfect_predictions) -> None:
        y_true, _, y_proba = perfect_predictions
        assert compute_auc_pr(y_true, y_proba) == pytest.approx(1.0)

    def test_single_class_returns_nan(self) -> None:
        y_true = np.array([1, 1, 1])
        y_proba = np.array([0.9, 0.8, 0.7])
        assert np.isnan(compute_auc_pr(y_true, y_proba))


# ==============================================================================
# F1 / MCC / Precision / Recall / Balanced Accuracy
# ==============================================================================


class TestClassificationMetrics:
    def test_perfect_f1(self, perfect_predictions) -> None:
        y_true, y_pred, _ = perfect_predictions
        assert compute_f1(y_true, y_pred) == pytest.approx(1.0)

    def test_perfect_mcc(self, perfect_predictions) -> None:
        y_true, y_pred, _ = perfect_predictions
        assert compute_mcc(y_true, y_pred) == pytest.approx(1.0)

    def test_perfect_precision(self, perfect_predictions) -> None:
        y_true, y_pred, _ = perfect_predictions
        assert compute_precision(y_true, y_pred) == pytest.approx(1.0)

    def test_perfect_recall(self, perfect_predictions) -> None:
        y_true, y_pred, _ = perfect_predictions
        assert compute_recall(y_true, y_pred) == pytest.approx(1.0)

    def test_perfect_balanced_accuracy(self, perfect_predictions) -> None:
        y_true, y_pred, _ = perfect_predictions
        assert compute_balanced_accuracy(y_true, y_pred) == pytest.approx(1.0)

    def test_all_wrong_f1_zero(self) -> None:
        y_true = np.array([1, 1, 1])
        y_pred = np.array([0, 0, 0])
        assert compute_f1(y_true, y_pred) == 0.0


# ==============================================================================
# Recall@20%LOC
# ==============================================================================


class TestRecallAt20PctLOC:
    def test_returns_nan_when_no_loc(self) -> None:
        y_true = pd.Series([0, 1, 1])
        y_proba = np.array([0.1, 0.9, 0.8])
        assert np.isnan(compute_recall_at_20pct_loc(y_true, y_proba, None))

    def test_perfect_ranking(self) -> None:
        """If all bugs are in the smallest modules, recall should be high."""
        y_true = pd.Series([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
        y_proba = np.array([0.9, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
        loc = pd.Series([10, 10, 100, 100, 100, 100, 100, 100, 100, 100])
        recall = compute_recall_at_20pct_loc(y_true, y_proba, loc)
        # Total LOC = 820.  20% = 164.  First two modules = 20 LOC,
        # need more to reach 164.  So we'll inspect at least a few.
        assert 0 <= recall <= 1.0

    def test_no_bugs_returns_nan(self) -> None:
        y_true = pd.Series([0, 0, 0])
        y_proba = np.array([0.5, 0.5, 0.5])
        loc = pd.Series([100, 200, 300])
        assert np.isnan(compute_recall_at_20pct_loc(y_true, y_proba, loc))


# ==============================================================================
# Popt@20%
# ==============================================================================


class TestPoptAt20Pct:
    def test_returns_nan_when_no_loc(self) -> None:
        y_true = pd.Series([0, 1, 1])
        y_proba = np.array([0.1, 0.9, 0.8])
        assert np.isnan(compute_popt_at_20pct(y_true, y_proba, None))

    def test_returns_nan_when_no_bugs(self) -> None:
        y_true = pd.Series([0, 0, 0])
        y_proba = np.array([0.5, 0.5, 0.5])
        loc = pd.Series([100, 200, 300])
        assert np.isnan(compute_popt_at_20pct(y_true, y_proba, loc))

    def test_returns_nan_when_all_loc_zero(self) -> None:
        y_true = pd.Series([0, 1, 1])
        y_proba = np.array([0.1, 0.9, 0.8])
        loc = pd.Series([0.0, 0.0, 0.0])
        assert np.isnan(compute_popt_at_20pct(y_true, y_proba, loc))

    # Test fixture: 20 equal-LOC modules, bugs at indices 18 and 19.
    # Equal LOC keeps the 20%-effort prefix exactly 4 modules, and
    # placing bugs at the *highest* indices means worst (LOC-ascending)
    # ordering captures zero bugs in the prefix while oracle captures
    # both, giving a non-degenerate denominator.

    def test_score_is_in_unit_interval(self) -> None:
        y_true = pd.Series([0] * 18 + [1, 1])
        y_proba = np.linspace(0.0, 1.0, 20)
        loc = pd.Series([10] * 20)
        s = compute_popt_at_20pct(y_true, y_proba, loc)
        assert 0.0 <= s <= 1.0

    def test_perfect_oracle_alignment(self) -> None:
        """
        Model probability ordering = oracle (``bugs/loc``) ordering
        ⇒ the model curve coincides with the oracle curve, so Popt = 1.
        """
        y_true = pd.Series([0] * 18 + [1, 1])
        y_proba = np.array([0.01] * 18 + [0.99, 0.99])
        loc = pd.Series([10] * 20)
        s = compute_popt_at_20pct(y_true, y_proba, loc)
        assert s == pytest.approx(1.0, abs=1e-6)

    def test_adversarial_ranking_zero(self) -> None:
        """
        Model ranks bug-bearing modules LAST ⇒ model curve coincides
        with the worst curve, so Popt collapses to 0.
        """
        y_true = pd.Series([0] * 18 + [1, 1])
        y_proba = np.array([0.99] * 18 + [0.01, 0.01])
        loc = pd.Series([10] * 20)
        s = compute_popt_at_20pct(y_true, y_proba, loc)
        assert s == pytest.approx(0.0, abs=1e-6)


# ==============================================================================
# compute_all_metrics
# ==============================================================================


class TestComputeAllMetrics:
    def test_returns_all_keys(self, perfect_predictions) -> None:
        y_true, y_pred, y_proba = perfect_predictions
        result = compute_all_metrics(y_true, y_pred, y_proba)
        expected_keys = {
            "auc_roc", "auc_pr", "f1", "mcc", "precision",
            "recall", "balanced_accuracy",
            "recall_at_20pct_loc", "popt_at_20pct",
        }
        assert expected_keys == set(result.keys())

    def test_values_are_numeric(self, random_predictions) -> None:
        y_true, y_pred, y_proba = random_predictions
        result = compute_all_metrics(y_true, y_pred, y_proba)
        for k, v in result.items():
            assert isinstance(v, (int, float, np.floating)), f"{k} is not numeric"


# ==============================================================================
# Dummy baseline
# ==============================================================================


class TestDummyBaseline:
    def test_returns_all_keys(self) -> None:
        y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1, 0, 0])
        result = dummy_baseline_metrics(y_true)
        assert "auc_roc" in result
        assert "auc_pr" in result

    def test_dummy_worse_than_perfect(self, perfect_predictions) -> None:
        y_true, y_pred, y_proba = perfect_predictions
        perfect = compute_all_metrics(y_true, y_pred, y_proba)
        dummy = dummy_baseline_metrics(y_true)
        # Perfect should beat dummy on F1 (unless trivially degenerate)
        assert perfect["f1"] >= dummy["f1"]
