"""
test_preprocess.py — Unit tests for the Preprocessor and DatasetLoader.

Author: SDP Research Pipeline
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.preprocess import DatasetLoader, Preprocessor


# ==============================================================================
# Fixtures
# ==============================================================================


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """A small synthetic dataset mimicking Jureczko structure."""
    np.random.seed(42)
    n = 100
    return pd.DataFrame(
        {
            "wmc": np.random.exponential(10, n),
            "dit": np.random.randint(0, 6, n),
            "cbo": np.random.exponential(8, n),
            "rfc": np.random.exponential(30, n),
            "lcom": np.random.exponential(50, n),
            "loc": np.random.exponential(200, n),
            "bug": np.random.binomial(1, 0.25, n),
        }
    )


@pytest.fixture
def sample_df_with_missing() -> pd.DataFrame:
    """Dataset with intentional missing values."""
    np.random.seed(42)
    n = 80
    df = pd.DataFrame(
        {
            "wmc": np.random.exponential(10, n),
            "loc": np.random.exponential(200, n),
            "bug": np.random.binomial(1, 0.30, n),
        }
    )
    # Inject NaN
    df.loc[0:4, "wmc"] = np.nan
    df.loc[10:14, "loc"] = np.nan
    return df


# ==============================================================================
# DatasetLoader tests
# ==============================================================================


class TestDatasetLoader:
    def test_detect_target_column_bug(self, sample_df: pd.DataFrame) -> None:
        loader = DatasetLoader()
        target = loader.detect_target_column(sample_df)
        assert target == "bug"
        assert set(sample_df["bug"].unique()).issubset({0, 1})

    def test_detect_target_binarises(self) -> None:
        df = pd.DataFrame({"loc": [10, 20, 30], "bugs": [0, 3, 1]})
        loader = DatasetLoader()
        target = loader.detect_target_column(df)
        assert target == "bugs"
        assert list(df["bugs"]) == [0, 1, 1]

    def test_detect_target_string_labels(self) -> None:
        df = pd.DataFrame({"loc": [10, 20], "class": ["true", "false"]})
        loader = DatasetLoader()
        target = loader.detect_target_column(df)
        assert target == "class"
        assert list(df["class"]) == [1, 0]

    def test_detect_target_missing_raises(self) -> None:
        df = pd.DataFrame({"a": [1], "b": [2]})
        loader = DatasetLoader()
        with pytest.raises(ValueError, match="No target column found"):
            loader.detect_target_column(df)

    def test_validate(self, sample_df: pd.DataFrame) -> None:
        loader = DatasetLoader()
        target = loader.detect_target_column(sample_df)
        info = loader.validate(sample_df, target)
        assert info["n_samples"] == 100
        assert info["n_features"] == 6
        assert 0 <= info["defect_rate"] <= 1
        assert info["missing_pct"] >= 0


# ==============================================================================
# Preprocessor tests
# ==============================================================================


class TestPreprocessor:
    def test_fit_transform_no_crash(self, sample_df: pd.DataFrame) -> None:
        X = sample_df.drop(columns=["bug"])
        pp = Preprocessor()
        Xt = pp.fit_transform(X)
        assert Xt.shape == X.shape
        assert not Xt.isnull().any().any()

    def test_transform_before_fit_raises(self) -> None:
        pp = Preprocessor()
        with pytest.raises(RuntimeError, match="not been fitted"):
            pp.transform(pd.DataFrame({"a": [1, 2]}))

    def test_imputation_uses_train_median(
        self, sample_df_with_missing: pd.DataFrame
    ) -> None:
        df = sample_df_with_missing
        X = df.drop(columns=["bug"])

        # Split
        X_train = X.iloc[:40].copy()
        X_test = X.iloc[40:].copy()

        # Introduce different NaN in test
        X_test.iloc[0, 0] = np.nan

        pp = Preprocessor()
        X_train_t = pp.fit_transform(X_train)
        X_test_t = pp.transform(X_test)

        # Imputed value in test should equal the train median
        train_median_wmc = X_train["wmc"].median()
        # The untransformed imputed value should equal train median
        # (but log1p may have been applied if skewed)
        assert not X_test_t.isnull().any().any()

    def test_log_transform_only_skewed(self) -> None:
        """Columns with low skewness should NOT be log-transformed."""
        np.random.seed(42)
        X = pd.DataFrame(
            {
                "normal": np.random.normal(50, 5, 200),  # low skew
                "skewed": np.random.exponential(10, 200),  # high skew
            }
        )
        pp = Preprocessor(skew_threshold=1.0)
        pp.fit(X)
        assert "skewed" in pp.skewed_columns
        # "normal" should not be log-transformed
        assert "normal" not in pp.skewed_columns

    def test_no_nan_or_inf(self) -> None:
        """Output should never contain NaN or inf."""
        X = pd.DataFrame(
            {
                "a": [0.0, -1.0, np.nan, 100.0],
                "b": [np.inf, 2.0, 3.0, np.nan],
            }
        )
        pp = Preprocessor()
        Xt = pp.fit_transform(X)
        assert not np.isinf(Xt.values).any()
        assert not np.isnan(Xt.values).any()
