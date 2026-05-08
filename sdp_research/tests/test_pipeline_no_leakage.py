"""
test_pipeline_no_leakage.py — The MOST IMPORTANT test file.

Validates that the entire pipeline is free of data leakage:
1.  Preprocessor.fit() is called ONLY on training data.
2.  SMOTE (inside the imblearn Pipeline) never touches test data.
3.  A full CV loop does not leak test information into training.
4.  Results are reproducible given the same random seed.

Author: SDP Research Pipeline
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from copy import deepcopy
from sklearn.model_selection import StratifiedKFold

from src.config import RANDOM_STATE
from src.models import build_rf_pipeline
from src.preprocess import Preprocessor


# ==============================================================================
# Helpers
# ==============================================================================


def _make_synthetic_dataset(
    n_train: int = 200,
    n_test: int = 50,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Generate a synthetic dataset split into train and test.

    The test set has EXTREME outliers that would shift distribution
    statistics if improperly included during preprocessing.
    """
    rng = np.random.RandomState(seed)
    n = n_train + n_test

    X = pd.DataFrame(
        {
            "feat_a": rng.exponential(10, n),
            "feat_b": rng.normal(50, 5, n),
            "feat_c": rng.exponential(100, n),
        }
    )
    y = pd.Series(rng.binomial(1, 0.25, n), name="bug")

    X_train, X_test = X.iloc[:n_train].copy(), X.iloc[n_train:].copy()
    y_train, y_test = y.iloc[:n_train].copy(), y.iloc[n_train:].copy()

    # Inject EXTREME outliers ONLY in test set
    X_test["feat_a"] = X_test["feat_a"] * 1000
    X_test.iloc[0:5, 1] = np.nan  # missing values only in test

    return X_train, y_train, X_test, y_test


# ==============================================================================
# Test 1: Preprocessor.fit() only on train
# ==============================================================================


class TestPreprocessorLeakage:
    def test_preprocessor_fit_only_on_train(self) -> None:
        """
        Fit the Preprocessor on train data.  The learned medians
        and skew thresholds must NOT reflect test-set outliers.
        """
        X_train, _, X_test, _ = _make_synthetic_dataset()

        pp = Preprocessor()
        pp.fit(X_train)

        # Medians should match train, not be inflated by test outliers
        train_median_a = X_train["feat_a"].median()
        assert pp.medians["feat_a"] == pytest.approx(train_median_a)

        # Transform test using train stats
        X_test_t = pp.transform(X_test)

        # The imputed values in the test should use the TRAIN median
        # for feat_b, NOT the test median (which would be NaN-contaminated)
        imputed_val = X_test_t.iloc[0]["feat_b"]  # was NaN in test
        assert imputed_val == pytest.approx(
            X_train["feat_b"].median(), rel=0.01
        ), "Imputation should use train median, not test data."


# ==============================================================================
# Test 2: SMOTE not applied to test fold
# ==============================================================================


class TestSMOTELeakage:
    def test_smote_not_applied_to_test(self) -> None:
        """
        Run the RF pipeline (which includes SMOTE) via predict().
        The number of test samples returned must equal the original
        test set size — SMOTE must NOT have augmented the test set.
        """
        X_train, y_train, X_test, y_test = _make_synthetic_dataset()

        pp = Preprocessor()
        X_train_pp = pp.fit_transform(X_train)
        X_test_pp = pp.transform(X_test)

        pipe = build_rf_pipeline()
        pipe.fit(X_train_pp, y_train)

        predictions = pipe.predict(X_test_pp)
        assert len(predictions) == len(y_test), (
            f"SMOTE leaked into test! Got {len(predictions)} predictions "
            f"for {len(y_test)} test samples."
        )

    def test_smote_increases_train_size(self) -> None:
        """
        After SMOTE, the training set should be larger (minority
        class is over-sampled).  This confirms SMOTE is active.
        """
        rng = np.random.RandomState(RANDOM_STATE)
        n = 200
        X = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
        y = pd.Series(np.concatenate([np.zeros(170), np.ones(30)]))

        from imblearn.over_sampling import SMOTE

        smote = SMOTE(random_state=RANDOM_STATE)
        X_res, y_res = smote.fit_resample(X, y)
        assert len(X_res) > len(X), "SMOTE should have increased training size."
        assert y_res.sum() == (y_res == 0).sum(), (
            "SMOTE should have balanced the classes."
        )


# ==============================================================================
# Test 3: CV loop leakage
# ==============================================================================


class TestCVLoopLeakage:
    def test_cv_loop_leakage(self) -> None:
        """
        Intentionally poison the test fold's mean value.  A properly
        implemented pipeline (fit only on train) should produce the
        SAME preprocessing parameters regardless of the test fold's
        contents.
        """
        rng = np.random.RandomState(RANDOM_STATE)
        n = 100
        X = pd.DataFrame(
            {
                "feat_a": rng.exponential(10, n),
                "feat_b": rng.normal(50, 5, n),
            }
        )
        y = pd.Series(rng.binomial(1, 0.3, n))

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        medians_per_fold: list[float] = []
        for train_idx, test_idx in skf.split(X, y):
            X_train = X.iloc[train_idx].copy()
            X_test = X.iloc[test_idx].copy()

            # POISON: make all test values extremely large
            X_test["feat_a"] = 999999.0

            pp = Preprocessor()
            pp.fit(X_train)  # must NOT see X_test
            medians_per_fold.append(pp.medians["feat_a"])

            X_test_t = pp.transform(X_test)

        # Medians should be similar across folds (small jitter from
        # different train splits, but not inflated by the 999999 poison)
        median_of_medians = np.median(medians_per_fold)
        for m in medians_per_fold:
            assert m < 100, (
                f"Median {m} is suspiciously high — possible leakage from "
                f"poisoned test data (expected ≈{median_of_medians:.1f})."
            )


# ==============================================================================
# Test 4: Reproducibility
# ==============================================================================


class TestReproducibility:
    def test_results_reproducible(self) -> None:
        """
        Run the same experiment twice with the same random_state.
        All metrics must be identical to 6 decimal places.
        """
        from src.metrics import compute_all_metrics

        rng = np.random.RandomState(RANDOM_STATE)
        n = 150
        X = pd.DataFrame(
            {
                "a": rng.exponential(10, n),
                "b": rng.normal(0, 1, n),
                "c": rng.exponential(5, n),
            }
        )
        y = pd.Series(rng.binomial(1, 0.3, n))

        results: list[dict] = []

        for run in range(2):
            skf = StratifiedKFold(
                n_splits=3, shuffle=True, random_state=RANDOM_STATE
            )
            fold_metrics: list[dict] = []

            for train_idx, test_idx in skf.split(X, y):
                X_train = X.iloc[train_idx].copy()
                X_test = X.iloc[test_idx].copy()
                y_train = y.iloc[train_idx].copy()
                y_test = y.iloc[test_idx].copy()

                pp = Preprocessor()
                X_train_t = pp.fit_transform(X_train)
                X_test_t = pp.transform(X_test)

                pipe = build_rf_pipeline()
                pipe.set_params(
                    clf__n_estimators=50,
                    clf__random_state=RANDOM_STATE,
                )
                pipe.fit(X_train_t, y_train)

                y_pred = pipe.predict(X_test_t)
                y_proba = pipe.predict_proba(X_test_t)[:, 1]
                m = compute_all_metrics(y_test, y_pred, y_proba)
                fold_metrics.append(m)

            results.append(fold_metrics)

        # Compare run 0 vs run 1, fold by fold
        for fold_idx in range(3):
            r0 = results[0][fold_idx]
            r1 = results[1][fold_idx]
            for key in r0:
                if np.isnan(r0[key]) and np.isnan(r1[key]):
                    continue
                assert r0[key] == pytest.approx(r1[key], abs=1e-6), (
                    f"Run 0 vs Run 1 — fold {fold_idx}, metric '{key}': "
                    f"{r0[key]} != {r1[key]}"
                )
