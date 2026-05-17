"""
experiments_wp.py — Within-Project defect prediction using Stratified K-Fold CV.

Design principles
-----------------
1.  **All preprocessing happens INSIDE the fold loop** on training data only.
2.  **SMOTE lives inside the imblearn Pipeline** — never touches test data.
3.  **Hyperparameter tuning is nested**: ``GridSearchCV`` runs inside each
    outer ``StratifiedKFold`` split (inner 3-fold CV on the training portion).
4.  **Results are appended to CSV after every dataset** to guard against
    crash-related data loss.

Can be executed as a script:
    ``python -m src.experiments_wp``

Author: SDP Research Pipeline
"""

from __future__ import annotations

import logging
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from tqdm import tqdm

from src.config import (
    CV_FOLDS,
    OUTER_N_JOBS,
    PARAM_GRIDS,
    RANDOM_STATE,
    RESULTS_DIR,
    LOG_FILE,
    LOG_FORMAT,
    LOG_DATEFMT,
    resolve_param_grid,
    should_skip_model,
)
from src.features import get_feature_groups
from src.metrics import compute_all_metrics, dummy_baseline_metrics
from src.models import get_all_pipelines
from src.preprocess import DatasetLoader, Preprocessor

logger = logging.getLogger(__name__)


# ==============================================================================
# Single experiment run (one dataset × one feature group × one model)
# ==============================================================================


def run_wp_experiment(
    dataset_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    feature_group: str,
    feature_cols: list[str],
    model_name: str,
    pipeline,
    param_grid: dict,
    loc_col: Optional[str] = None,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """
    Run stratified k-fold CV for **one** (dataset, feature_group, model).

    Parameters
    ----------
    dataset_name : str
    X : pd.DataFrame
        Full feature matrix (all columns; subsetting happens here).
    y : pd.Series
        Binary target.
    feature_group : str
        Name of the metric group (e.g. ``'STAT'``).
    feature_cols : list[str]
        Columns belonging to this feature group.
    model_name : str
    pipeline : imblearn.pipeline.Pipeline
    param_grid : dict
    loc_col : str, optional
        Column name for LOC (used in Recall@20%LOC).
    cv_folds : int
    random_state : int

    Returns
    -------
    pd.DataFrame
        One row per fold with all metrics and metadata.
    """
    skf = StratifiedKFold(
        n_splits=cv_folds, shuffle=True, random_state=random_state
    )
    fold_results: list[dict] = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), start=1):
        t0 = time.time()

        X_train_raw = X.iloc[train_idx][feature_cols].copy()
        X_test_raw = X.iloc[test_idx][feature_cols].copy()
        y_train = y.iloc[train_idx].copy()
        y_test = y.iloc[test_idx].copy()

        # LOC for effort-aware metric
        loc_test = None
        if loc_col and loc_col in X.columns:
            loc_test = X.iloc[test_idx][loc_col].copy()

        # --- Preprocessing (fit on train only) ---
        pp = Preprocessor()
        X_train = pp.fit_transform(X_train_raw)
        X_test = pp.transform(X_test_raw)

        # --- Nested hyperparameter tuning (inner 3-fold CV) ---
        inner_cv = StratifiedKFold(
            n_splits=min(3, cv_folds), shuffle=True, random_state=random_state
        )

        pipe = deepcopy(pipeline)
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="average_precision",
            cv=inner_cv,
            n_jobs=OUTER_N_JOBS,
            refit=True,
            error_score=0.0,
        )

        try:
            grid.fit(X_train, y_train)
        except Exception as exc:
            logger.error(
                "Fold %d failed for %s/%s/%s: %s",
                fold_idx, dataset_name, feature_group, model_name, exc,
            )
            continue

        y_pred = grid.predict(X_test)
        y_proba = grid.predict_proba(X_test)[:, 1]
        elapsed = time.time() - t0

        metrics = compute_all_metrics(y_test, y_pred, y_proba, loc_test)
        metrics.update(
            {
                "dataset": dataset_name,
                "feature_group": feature_group,
                "model": model_name,
                "fold": fold_idx,
                "n_train": len(y_train),
                "n_test": len(y_test),
                "defect_rate_train": round(y_train.mean(), 4),
                "defect_rate_test": round(y_test.mean(), 4),
                "best_params": str(grid.best_params_),
                "runtime_seconds": round(elapsed, 2),
                "random_state": random_state,
                "timestamp": datetime.now().isoformat(),
            }
        )
        fold_results.append(metrics)

    return pd.DataFrame(fold_results)


# ==============================================================================
# Orchestrator — all datasets × feature groups × models
# ==============================================================================


def run_all_wp_experiments(
    datasets: dict,
    output_path: Optional[str] = None,
    cv_folds: int = CV_FOLDS,
) -> pd.DataFrame:
    """
    Run within-project experiments for every combination.

    Parameters
    ----------
    datasets : dict
        ``{name: (X, y, dataset_type, loc_col)}`` where *dataset_type* is
        ``'jureczko'`` or ``'aeeem'``.
    output_path : str, optional
        Path for the raw results CSV.  Defaults to
        ``results/tables/wp_results_raw.csv``.
    cv_folds : int

    Returns
    -------
    pd.DataFrame
        Concatenated per-fold results for all experiments.
    """
    if output_path is None:
        output_path = str(RESULTS_DIR / "wp_results_raw.csv")

    # --- Incremental mode: skip already-completed combos ---
    completed_combos: set = set()
    prior_frames: list[pd.DataFrame] = []
    if Path(output_path).exists():
        _prior = pd.read_csv(output_path)
        completed_combos = set(
            zip(_prior["dataset"], _prior["feature_group"], _prior["model"])
        )
        prior_frames.append(_prior)
        logger.info(
            "Incremental mode: %d existing combos found \u2014 will skip.",
            len(completed_combos),
        )

    all_results: list[pd.DataFrame] = []
    pipelines = get_all_pipelines()

    total_datasets = len(datasets)
    ds_bar = tqdm(datasets.items(), desc="Datasets", total=total_datasets)

    for ds_name, (X, y, ds_type, loc_col) in ds_bar:
        ds_bar.set_postfix_str(ds_name)

        # Determine target column for feature group extraction
        target_col = y.name if hasattr(y, "name") and y.name else "target"
        df_full = X.copy()
        df_full[target_col] = y
        groups = get_feature_groups(df_full, ds_type, target_col)

        for grp_name, grp_cols in groups.items():
            if grp_cols is None:
                logger.info(
                    "Skipping %s/%s — feature group not available.", ds_name, grp_name
                )
                continue

            for mdl_name, pipe_template in pipelines.items():
                if (ds_name, grp_name, mdl_name) in completed_combos:
                    continue
                if should_skip_model(mdl_name, len(X)):
                    logger.info(
                        "Skipping %s/%s/%s — size-gated exclusion (n=%d).",
                        ds_name, grp_name, mdl_name, len(X),
                    )
                    continue
                logger.info(
                    "Running WP: %s | %s | %s  (%d folds)",
                    ds_name, grp_name, mdl_name, cv_folds,
                )
                result = run_wp_experiment(
                    dataset_name=ds_name,
                    X=X,
                    y=y,
                    feature_group=grp_name,
                    feature_cols=grp_cols,
                    model_name=mdl_name,
                    pipeline=deepcopy(pipe_template),
                    param_grid=resolve_param_grid(mdl_name, len(X)),
                    loc_col=loc_col,
                    cv_folds=cv_folds,
                )
                all_results.append(result)

        # Append after each dataset completes — crash-safe
        if prior_frames or all_results:
            interim = pd.concat(prior_frames + all_results, ignore_index=True)
            interim.to_csv(output_path, index=False)
            logger.info("Saved interim results → %s (%d rows)", output_path, len(interim))

    # Final concatenation
    if not all_results and not prior_frames:
        logger.warning("No results produced.")
        return pd.DataFrame()

    final = pd.concat(prior_frames + all_results, ignore_index=True)
    final.to_csv(output_path, index=False)
    logger.info("Final WP results → %s (%d rows)", output_path, len(final))

    # ---------- Summary table (mean ± std per combination) ----------
    metric_cols = [
        "auc_roc", "auc_pr", "f1", "mcc", "precision",
        "recall", "balanced_accuracy",
        "recall_at_20pct_loc", "popt_at_20pct",
    ]
    group_cols = ["dataset", "feature_group", "model"]

    # Legacy CSVs from earlier pipeline versions may lack newer metric
    # columns (e.g. popt_at_20pct).  Pad missing columns with NaN so
    # the aggregator works regardless of source vintage.
    for mc in metric_cols:
        if mc not in final.columns:
            logger.warning(
                "Column '%s' missing from %s — legacy results? "
                "Filling with NaN; rerun experiments to populate it.",
                mc, output_path,
            )
            final[mc] = np.nan

    summary_rows: list[dict] = []
    for keys, group in final.groupby(group_cols):
        row = dict(zip(group_cols, keys))
        for mc in metric_cols:
            vals = group[mc].dropna()
            row[f"{mc}_mean"] = round(vals.mean(), 4) if len(vals) else np.nan
            row[f"{mc}_std"] = round(vals.std(), 4) if len(vals) else np.nan
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary_path = str(RESULTS_DIR / "wp_results_summary.csv")
    summary.to_csv(summary_path, index=False)
    logger.info("WP summary → %s", summary_path)

    # ---------- Dummy baseline ----------
    baseline_rows: list[dict] = []
    for ds_name, (X, y, ds_type, loc_col) in datasets.items():
        loc_vals = X[loc_col] if loc_col and loc_col in X.columns else None
        bl = dummy_baseline_metrics(y, loc_vals)
        bl["dataset"] = ds_name
        bl["model"] = "DummyStratified"
        bl["feature_group"] = "ALL"
        baseline_rows.append(bl)
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_path = str(RESULTS_DIR / "wp_baseline.csv")
    baseline_df.to_csv(baseline_path, index=False)
    logger.info("Baseline → %s", baseline_path)

    return final


# ==============================================================================
# Script entry point
# ==============================================================================

def _setup_logging() -> None:
    """Configure root logger for experiment scripts."""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    # Console
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
    root.addHandler(ch)
    # File
    fh = logging.FileHandler(str(LOG_FILE), mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=LOG_DATEFMT))
    root.addHandler(fh)


def _load_all_datasets() -> dict:
    """
    Load all downloaded datasets from ``data/processed/`` (or ``data/raw/``).

    Returns dict ``{name: (X, y, dataset_type, loc_col)}``.

    Cross-family CSV-stem collisions (e.g. ``jdt`` in both AEEEM and JIT,
    or ``ant-1.7`` in both Jureczko and MJ12A) are disambiguated by
    prefixing the later-loaded family's entry with ``{family}_``. The
    iteration order jureczko → aeeem → nasa → jit → bughunter → mj12a
    means the earliest-loaded family keeps the bare project name.
    """
    from src.config import (
        JURECZKO_RAW_DIR,
        AEEEM_RAW_DIR,
        NASA_RAW_DIR,
        JIT_RAW_DIR,
        BUGHUNTER_RAW_DIR,
        MJ12A_RAW_DIR,
        PROCESSED_DIR,
    )

    loader = DatasetLoader()
    datasets: dict = {}

    family_dirs = [
        (JURECZKO_RAW_DIR, "jureczko"),
        (AEEEM_RAW_DIR, "aeeem"),
        (NASA_RAW_DIR, "nasa"),
        (JIT_RAW_DIR, "jit"),
        (BUGHUNTER_RAW_DIR, "bughunter"),
        (MJ12A_RAW_DIR, "mj12a"),
    ]

    stem_count: dict[str, int] = {}
    for ds_dir, _ in family_dirs:
        if not ds_dir.exists():
            continue
        for csv_path in ds_dir.glob("*.csv"):
            stem_count[csv_path.stem] = stem_count.get(csv_path.stem, 0) + 1

    claimed_stems: set[str] = set()

    # Prefer processed if available, else raw
    for ds_dir, ds_type in family_dirs:
        if not ds_dir.exists():
            continue
        for csv_path in sorted(ds_dir.glob("*.csv")):
            stem = csv_path.stem
            if stem_count.get(stem, 1) > 1 and stem in claimed_stems:
                ds_name = f"{ds_type}_{stem}"
            else:
                ds_name = stem
                claimed_stems.add(stem)
            try:
                df = loader.load(csv_path, source="csv")
                target_col = loader.detect_target_column(df)
                y = df[target_col]
                X = df.drop(columns=[target_col])

                # Drop non-numeric identifier columns
                non_numeric = X.select_dtypes(exclude=["number"]).columns.tolist()
                if non_numeric:
                    logger.info("Dropping non-numeric columns: %s", non_numeric)
                    X = X.drop(columns=non_numeric)

                # Detect LOC column
                loc_col = None
                for candidate in ["loc", "linesOfCode", "LOC", "TLOC", "numberOfLinesOfCode",
                                  "LOC_TOTAL", "NUMBER_OF_LINES", "LOC_EXECUTABLE",
                                  "LT", "LA", "LD"]:
                    lc = {c.lower(): c for c in X.columns}
                    if candidate.lower() in lc:
                        loc_col = lc[candidate.lower()]
                        break

                datasets[ds_name] = (X, y, ds_type, loc_col)
                logger.info(
                    "Loaded %s  (%d×%d, defect_rate=%.2f%%, loc_col=%s)",
                    ds_name, *X.shape, y.mean() * 100, loc_col,
                )
            except Exception as exc:
                logger.error("Failed to load %s: %s", ds_name, exc)

    return datasets


if __name__ == "__main__":
    _setup_logging()
    np.random.seed(RANDOM_STATE)
    logger.info("=" * 60)
    logger.info("WITHIN-PROJECT EXPERIMENT  started %s", datetime.now().isoformat())
    logger.info("=" * 60)

    datasets = _load_all_datasets()
    if not datasets:
        logger.error("No datasets found. Run data/download_data.py first.")
        sys.exit(1)

    run_all_wp_experiments(datasets)

    logger.info("=" * 60)
    logger.info("WITHIN-PROJECT EXPERIMENT  completed %s", datetime.now().isoformat())
    logger.info("=" * 60)
