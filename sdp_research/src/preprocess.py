"""
preprocess.py — Dataset loading, validation, and stateful preprocessing.

Design Philosophy
-----------------
The ``Preprocessor`` class is **stateful**: call ``fit(X_train)`` to learn
statistics (skewness thresholds, imputation medians) and ``transform(X)``
to apply them.  This guarantees that test-fold / test-project data is NEVER
used to derive transformation parameters — a critical safeguard against
data leakage.

Author: SDP Research Pipeline
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMN_CANDIDATES

logger = logging.getLogger(__name__)


# ==============================================================================
# DatasetLoader — load CSV / OpenML into a uniform DataFrame
# ==============================================================================
class DatasetLoader:
    """Load raw CSV or OpenML datasets into a standardised DataFrame."""

    def load(
        self,
        path_or_id: Union[str, Path, int],
        source: str = "csv",
    ) -> pd.DataFrame:
        """
        Load a single dataset.

        Parameters
        ----------
        path_or_id : str, Path, or int
            File path for CSVs or OpenML dataset ID (int).
        source : str
            One of ``'csv'`` or ``'openml'``.

        Returns
        -------
        pd.DataFrame
            Raw DataFrame with all original columns.
        """
        if source == "openml":
            return self._load_openml(int(path_or_id))
        return self._load_csv(Path(path_or_id))

    # ------------------------------------------------------------------
    @staticmethod
    def _load_csv(path: Path) -> pd.DataFrame:
        """Read a CSV, handling common encoding quirks."""
        for enc in ("utf-8", "latin-1", "cp1252"):
            try:
                df = pd.read_csv(path, encoding=enc)
                logger.info("Loaded %s  (%d rows, %d cols)", path.name, *df.shape)
                return df
            except UnicodeDecodeError:
                continue
        raise ValueError(f"Cannot read {path} with any known encoding.")

    @staticmethod
    def _load_openml(dataset_id: int) -> pd.DataFrame:
        """Pull a dataset from OpenML by numeric ID."""
        import openml

        ds = openml.datasets.get_dataset(dataset_id)
        X, y, _, attr_names = ds.get_data(
            target=ds.default_target_attribute,
            dataset_format="dataframe",
        )
        df = X.copy()
        df[ds.default_target_attribute] = y
        logger.info(
            "Loaded OpenML ID %d  (%d rows, %d cols)", dataset_id, *df.shape
        )
        return df

    # ------------------------------------------------------------------
    @staticmethod
    def detect_target_column(df: pd.DataFrame) -> str:
        """
        Identify the defect-label column by trying known candidate names.

        The column is binarised in-place: values > 0 → 1, else 0.

        Returns
        -------
        str
            Name of the detected (and binarised) target column.

        Raises
        ------
        ValueError
            If none of the candidate names match.
        """
        cols_lower = {c.lower(): c for c in df.columns}
        for candidate in TARGET_COLUMN_CANDIDATES:
            if candidate.lower() in cols_lower:
                col = cols_lower[candidate.lower()]
                # Binarise: >0 → buggy (1), else clean (0)
                if df[col].dtype == object or df[col].dtype.name == "category":
                    # Handle string labels like 'true'/'false' or 'Y'/'N'
                    mapping = {
                        "true": 1,
                        "false": 0,
                        "yes": 1,
                        "no": 0,
                        "y": 1,
                        "n": 0,
                        "1": 1,
                        "0": 0,
                        1: 1,
                        0: 0,
                        True: 1,
                        False: 0,
                    }
                    df[col] = (
                        df[col]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .map(mapping)
                        .fillna(0)
                        .astype(int)
                    )
                else:
                    df[col] = (df[col].fillna(0).astype(float) > 0).astype(int)
                logger.info(
                    "Target column: '%s'  defect-rate %.2f%%",
                    col,
                    df[col].mean() * 100,
                )
                return col
        raise ValueError(
            f"No target column found. Tried: {TARGET_COLUMN_CANDIDATES}. "
            f"Available: {list(df.columns)}"
        )

    # ------------------------------------------------------------------
    @staticmethod
    def validate(df: pd.DataFrame, target_col: str) -> dict:
        """
        Return summary statistics for a loaded dataset.

        Parameters
        ----------
        df : pd.DataFrame
        target_col : str

        Returns
        -------
        dict
            Keys: n_samples, n_features, defect_rate, missing_pct
        """
        n_samples, n_cols = df.shape
        n_features = n_cols - 1  # exclude target
        defect_rate = df[target_col].mean()
        missing_pct = df.drop(columns=[target_col]).isnull().mean().mean() * 100
        return {
            "n_samples": n_samples,
            "n_features": n_features,
            "defect_rate": round(defect_rate, 4),
            "missing_pct": round(missing_pct, 4),
        }


# ==============================================================================
# Preprocessor — stateful fit/transform (leakage-safe)
# ==============================================================================
class Preprocessor:
    """
    Stateful preprocessing: log-transform skewed features and impute
    missing values with medians learned **only** from training data.

    Usage
    -----
    >>> pp = Preprocessor(skew_threshold=1.0)
    >>> X_train = pp.fit_transform(X_train)
    >>> X_test  = pp.transform(X_test)       # uses train stats!

    Parameters
    ----------
    skew_threshold : float
        Features with absolute skewness above this value (measured on
        the training split) will be log1p-transformed.
    """

    def __init__(self, skew_threshold: float = 1.0) -> None:
        self.skew_threshold = skew_threshold
        self._fitted: bool = False
        self._skewed_cols: list[str] = []
        self._medians: pd.Series = pd.Series(dtype=float)

    # ------------------------------------------------------------------
    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        """
        Learn transformation parameters from training data.

        Parameters
        ----------
        X : pd.DataFrame
            Training features (target column must NOT be included).

        Returns
        -------
        Preprocessor
            self, for chaining.
        """
        numeric = X.select_dtypes(include=[np.number])
        # 1. Identify columns that need log1p (high positive skew)
        skew = numeric.skew()
        self._skewed_cols = skew[skew.abs() > self.skew_threshold].index.tolist()
        logger.debug("Skewed columns (%d): %s", len(self._skewed_cols), self._skewed_cols)

        # 2. Compute medians for imputation (on raw data, before log)
        self._medians = numeric.median()

        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply learned transformations.

        Parameters
        ----------
        X : pd.DataFrame
            Features to transform (train or test).

        Returns
        -------
        pd.DataFrame
            Transformed copy.
        """
        if not self._fitted:
            raise RuntimeError("Preprocessor has not been fitted. Call fit() first.")

        Xt = X.copy()

        # 1. Impute missing values with medians from training set
        for col in Xt.columns:
            if col in self._medians.index and Xt[col].isnull().any():
                Xt[col] = Xt[col].fillna(self._medians[col])

        # 2. Log1p transform skewed columns (clip negatives to 0 first)
        for col in self._skewed_cols:
            if col in Xt.columns:
                Xt[col] = np.log1p(Xt[col].clip(lower=0))

        # 3. Drop any remaining non-numeric columns (e.g. name/version strings)
        non_numeric = Xt.select_dtypes(exclude=[np.number]).columns.tolist()
        if non_numeric:
            logger.warning("Dropping non-numeric columns: %s", non_numeric)
            Xt = Xt.drop(columns=non_numeric)

        # 4. Final safety: replace any remaining NaN/inf with 0
        Xt = Xt.replace([np.inf, -np.inf], np.nan).fillna(0)

        return Xt

    # ------------------------------------------------------------------
    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Convenience: fit then transform in one call."""
        return self.fit(X).transform(X)

    # ------------------------------------------------------------------
    @property
    def skewed_columns(self) -> list[str]:
        """Columns identified as skewed during fit."""
        return list(self._skewed_cols)

    @property
    def medians(self) -> pd.Series:
        """Medians learned during fit."""
        return self._medians.copy()
