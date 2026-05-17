"""
experiments_cp.py — Cross-Project defect prediction using
Leave-One-Project-Out (LOPO).

For each project *P*, all other projects in the same family (Jureczko or
AEEEM) are pooled as training data.  The model is trained on the pool and
evaluated on *P*.

Can be executed as a script:
    ``python -m src.experiments_cp``

Author: SDP Research Pipeline
"""

from __future__ import annotations

import logging
import os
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
from src.metrics import compute_all_metrics
from src.models import get_all_pipelines
from src.preprocess import Preprocessor

logger = logging.getLogger(__name__)


# ==============================================================================
# Utility — align features across projects
# ==============================================================================


def align_features(
    train_X: pd.DataFrame,
    test_X: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Take the intersection of *feature_cols* with columns available in
    **both** *train_X* and *test_X*.

    Parameters
    ----------
    train_X : pd.DataFrame
    test_X : pd.DataFrame
    feature_cols : list[str]

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, list[str]]
        Aligned train, aligned test, and the common column list.
    """
    common = [c for c in feature_cols if c in train_X.columns and c in test_X.columns]
    if len(common) < len(feature_cols):
        dropped = set(feature_cols) - set(common)
        logger.warning(
            "Cross-project alignment: dropped %d features not present "
            "in both train and test: %s",
            len(dropped),
            dropped,
        )
    return train_X[common], test_X[common], common


# ==============================================================================
# Single LOPO iteration
# ==============================================================================


def run_cp_experiment(
    train_datasets: dict,
    test_dataset_name: str,
    test_X: pd.DataFrame,
    test_y: pd.Series,
    feature_group: str,
    feature_cols: list[str],
    model_name: str,
    pipeline,
    param_grid: dict,
    loc_col: Optional[str] = None,
) -> dict:
    """
    Train on pooled projects, test on one held-out project.

    Parameters
    ----------
    train_datasets : dict
        ``{name: (X, y, dataset_type, loc_col)}`` — every project
        *except* the test project.
    test_dataset_name : str
    test_X, test_y : pd.DataFrame, pd.Series
    feature_group : str
    feature_cols : list[str]
    model_name : str
    pipeline : imblearn.pipeline.Pipeline
    param_grid : dict
    loc_col : str, optional

    Returns
    -------
    dict
        Single result row with all metrics and metadata.
    """
    t0 = time.time()

    # 1. Pool training data from all other projects
    train_frames_X: list[pd.DataFrame] = []
    train_frames_y: list[pd.Series] = []

    for name, (tX, ty, _, _) in train_datasets.items():
        # Select only the feature columns that exist
        available = [c for c in feature_cols if c in tX.columns]
        if len(available) < 2:
            logger.warning(
                "Skipping train project %s — too few matching features.", name
            )
            continue
        train_frames_X.append(tX[available])
        train_frames_y.append(ty)

    if not train_frames_X:
        logger.error(
            "No valid training projects for %s/%s/%s.",
            test_dataset_name, feature_group, model_name,
        )
        return {}

    pool_X = pd.concat(train_frames_X, ignore_index=True)
    pool_y = pd.concat(train_frames_y, ignore_index=True)

    # 2. Align columns between pooled train and test
    pool_X, test_X_aligned, common_cols = align_features(
        pool_X, test_X, feature_cols
    )
    if len(common_cols) < 2:
        logger.error(
            "Fewer than 2 common features for %s/%s/%s — skipping.",
            test_dataset_name, feature_group, model_name,
        )
        return {}

    # 3. Preprocess: fit on train pool, transform both
    pp = Preprocessor()
    pool_X = pp.fit_transform(pool_X)
    test_X_transformed = pp.transform(test_X_aligned)

    # 4. Hyperparameter tuning on the training pool (3-fold inner CV)
    inner_cv = StratifiedKFold(
        n_splits=3, shuffle=True, random_state=RANDOM_STATE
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
        grid.fit(pool_X, pool_y)
    except Exception as exc:
        logger.error(
            "CP experiment failed for test=%s / %s / %s: %s",
            test_dataset_name, feature_group, model_name, exc,
        )
        return {}

    # 5. Evaluate on held-out project
    y_pred = grid.predict(test_X_transformed)
    y_proba = grid.predict_proba(test_X_transformed)[:, 1]
    elapsed = time.time() - t0

    loc_test = None
    if loc_col and loc_col in test_X.columns:
        loc_test = test_X[loc_col]

    metrics = compute_all_metrics(test_y, y_pred, y_proba, loc_test)
    metrics.update(
        {
            "test_dataset": test_dataset_name,
            "feature_group": feature_group,
            "model": model_name,
            "n_train": len(pool_y),
            "n_test": len(test_y),
            "n_train_projects": len(train_frames_X),
            "defect_rate_train": round(pool_y.mean(), 4),
            "defect_rate_test": round(test_y.mean(), 4),
            "n_features": len(common_cols),
            "best_params": str(grid.best_params_),
            "runtime_seconds": round(elapsed, 2),
            "random_state": RANDOM_STATE,
            "timestamp": datetime.now().isoformat(),
        }
    )
    return metrics


# ==============================================================================
# Orchestrator — LOPO across all projects
# ==============================================================================


def run_all_cp_experiments(
    datasets: dict,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Run LOPO cross-project prediction for every combination.

    Parameters
    ----------
    datasets : dict
        ``{name: (X, y, dataset_type, loc_col)}``.
    output_path : str, optional

    Returns
    -------
    pd.DataFrame
    """
    if output_path is None:
        output_path = str(RESULTS_DIR / "cp_results_raw.csv")

    # --- Incremental mode: skip already-completed combos ---
    completed_combos: set = set()
    prior_df: pd.DataFrame = pd.DataFrame()
    if Path(output_path).exists():
        prior_df = pd.read_csv(output_path)
        completed_combos = set(
            zip(prior_df["test_dataset"], prior_df["feature_group"], prior_df["model"])
        )
        logger.info(
            "Incremental mode: %d existing CP combos found \u2014 will skip.",
            len(completed_combos),
        )

    pipelines = get_all_pipelines()
    all_results: list[dict] = []

    # Group datasets by family
    families: dict[str, dict] = {}
    for name, (X, y, ds_type, loc_col) in datasets.items():
        families.setdefault(ds_type.lower(), {})[name] = (X, y, ds_type, loc_col)

    for family_name, family_ds in families.items():
        if len(family_ds) < 2:
            logger.warning(
                "Family '%s' has fewer than 2 projects — skipping CP.", family_name
            )
            continue

        # Determine feature groups from any representative dataset
        rep_name = list(family_ds.keys())[0]
        rep_X, rep_y, rep_type, _ = family_ds[rep_name]
        target_col = rep_y.name if hasattr(rep_y, "name") and rep_y.name else "target"
        df_tmp = rep_X.copy()
        df_tmp[target_col] = rep_y
        groups = get_feature_groups(df_tmp, rep_type, target_col)

        for test_name in tqdm(
            family_ds, desc=f"CP [{family_name}]", leave=True
        ):
            test_X, test_y, _, loc_col = family_ds[test_name]
            train_ds = {k: v for k, v in family_ds.items() if k != test_name}

            for grp_name, grp_cols in groups.items():
                if grp_cols is None:
                    continue
                for mdl_name, pipe_template in pipelines.items():
                    if (test_name, grp_name, mdl_name) in completed_combos:
                        continue
                    n_train = sum(len(v[0]) for v in train_ds.values())
                    if should_skip_model(mdl_name, n_train):
                        logger.info(
                            "Skipping CP: test=%s | %s | %s — size-gated (n_train=%d).",
                            test_name, grp_name, mdl_name, n_train,
                        )
                        continue
                    logger.info(
                        "CP: test=%s | %s | %s", test_name, grp_name, mdl_name
                    )
                    result = run_cp_experiment(
                        train_datasets=train_ds,
                        test_dataset_name=test_name,
                        test_X=test_X,
                        test_y=test_y,
                        feature_group=grp_name,
                        feature_cols=grp_cols,
                        model_name=mdl_name,
                        pipeline=deepcopy(pipe_template),
                        param_grid=resolve_param_grid(mdl_name, n_train),
                        loc_col=loc_col,
                    )
                    if result:
                        all_results.append(result)

            # Save after each test project
            if all_results:
                interim = pd.DataFrame(all_results)
                interim.to_csv(output_path, index=False)

    # Combine prior + new results
    new_df = pd.DataFrame(all_results) if all_results else pd.DataFrame()
    parts = []
    if not prior_df.empty:
        parts.append(prior_df)
    if not new_df.empty:
        parts.append(new_df)

    if not parts:
        logger.warning("No CP results produced.")
        return pd.DataFrame()

    final = pd.concat(parts, ignore_index=True)
    final.to_csv(output_path, index=False)
    logger.info("CP results → %s (%d rows)", output_path, len(final))

    # ---------- WP vs CP comparison ----------
    _save_wp_cp_comparison(final)

    return final


# ==============================================================================
# Cross-Family Cross-Project (CFCP) — train on family A, test on family B≠A
# ==============================================================================


def run_cross_family_cp(
    datasets: dict,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Train on every project of one family (e.g. Jureczko CK metrics)
    and test on every project of every *other* family (AEEEM process,
    NASA Halstead/McCabe).

    This is a strictly harder generalisation test than the in-family
    LOPO performed by :func:`run_all_cp_experiments`: the train and
    test distributions differ in language paradigm, metric provenance,
    and module granularity.  Performance here is informative about how
    far a "lightweight" SDP model transfers across software ecosystems.

    Parameters
    ----------
    datasets : dict
        Same structure as :func:`run_all_cp_experiments`:
        ``{name: (X, y, dataset_type, loc_col)}``.
    output_path : str, optional
        Defaults to ``results/tables/cfcp_results_raw.csv``.

    Returns
    -------
    pd.DataFrame
        One row per (train_family, test_project, feature_group, model).
    """
    if output_path is None:
        output_path = str(RESULTS_DIR / "cfcp_results_raw.csv")

    # Group datasets by family
    families: dict[str, dict] = {}
    for name, (X, y, ds_type, loc_col) in datasets.items():
        families.setdefault(ds_type.lower(), {})[name] = (X, y, ds_type, loc_col)

    if len(families) < 2:
        logger.warning(
            "CFCP requires ≥ 2 dataset families; got %d. Skipping.",
            len(families),
        )
        return pd.DataFrame()

    pipelines = get_all_pipelines()
    rows: list[dict] = []

    # Incremental mode
    completed: set = set()
    if Path(output_path).exists():
        prior = pd.read_csv(output_path)
        completed = set(zip(
            prior["train_family"],
            prior["test_dataset"],
            prior["feature_group"],
            prior["model"],
        ))
        rows.extend(prior.to_dict("records"))
        logger.info("CFCP incremental: %d existing rows.", len(completed))

    for tr_fam, tr_ds in families.items():
        # The training family defines available feature groups
        rep_name = next(iter(tr_ds))
        rep_X, rep_y, rep_t, _ = tr_ds[rep_name]
        target_col = rep_y.name if hasattr(rep_y, "name") and rep_y.name else "target"
        df_tmp = rep_X.copy()
        df_tmp[target_col] = rep_y
        groups = get_feature_groups(df_tmp, rep_t, target_col)

        for te_fam, te_ds in families.items():
            if tr_fam == te_fam:
                continue
            for te_name, (teX, teY, _, lc) in tqdm(
                te_ds.items(),
                desc=f"CFCP [{tr_fam}->{te_fam}]",
                leave=True,
            ):
                for grp_name, grp_cols in groups.items():
                    if grp_cols is None:
                        continue
                    for mdl_name, pipe_template in pipelines.items():
                        key = (tr_fam, te_name, grp_name, mdl_name)
                        if key in completed:
                            continue
                        n_train = sum(len(v[0]) for v in tr_ds.values())
                        if should_skip_model(mdl_name, n_train):
                            logger.info(
                                "Skipping CFCP: %s->%s | %s | %s — size-gated (n_train=%d).",
                                tr_fam, te_name, grp_name, mdl_name, n_train,
                            )
                            continue
                        logger.info(
                            "CFCP: train=%s -> test=%s | %s | %s",
                            tr_fam, te_name, grp_name, mdl_name,
                        )
                        result = run_cp_experiment(
                            train_datasets=tr_ds,
                            test_dataset_name=te_name,
                            test_X=teX,
                            test_y=teY,
                            feature_group=grp_name,
                            feature_cols=grp_cols,
                            model_name=mdl_name,
                            pipeline=deepcopy(pipe_template),
                            param_grid=resolve_param_grid(mdl_name, n_train),
                            loc_col=lc,
                        )
                        if not result:
                            continue
                        result["train_family"] = tr_fam
                        result["test_family"] = te_fam
                        rows.append(result)
                        # Crash-safe persist after every fit
                        pd.DataFrame(rows).to_csv(output_path, index=False)

    final = pd.DataFrame(rows)
    final.to_csv(output_path, index=False)
    logger.info("CFCP results → %s (%d rows)", output_path, len(final))
    return final


def _save_wp_cp_comparison(cp_df: pd.DataFrame) -> None:
    """
    Join CP results with WP summary to compute the performance gap.
    Saves ``cp_vs_wp_comparison.csv``.
    """
    wp_summary_path = RESULTS_DIR / "wp_results_summary.csv"
    if not wp_summary_path.exists():
        logger.warning("WP summary not found — skipping WP-vs-CP comparison.")
        return

    wp = pd.read_csv(wp_summary_path)
    cp = cp_df.copy()

    # For WP: use mean AUC-PR per (dataset, feature_group, model)
    wp_agg = wp[["dataset", "feature_group", "model", "auc_pr_mean"]].copy()
    wp_agg = wp_agg.rename(columns={"auc_pr_mean": "wp_auc_pr"})

    # For CP: rename test_dataset → dataset for join
    cp_agg = (
        cp[["test_dataset", "feature_group", "model", "auc_pr"]]
        .rename(columns={"test_dataset": "dataset", "auc_pr": "cp_auc_pr"})
    )

    merged = pd.merge(
        wp_agg, cp_agg, on=["dataset", "feature_group", "model"], how="inner"
    )
    merged["delta"] = merged["wp_auc_pr"] - merged["cp_auc_pr"]
    merged["pct_drop"] = (merged["delta"] / merged["wp_auc_pr"] * 100).round(2)

    out_path = str(RESULTS_DIR / "cp_vs_wp_comparison.csv")
    merged.to_csv(out_path, index=False)
    logger.info("WP-vs-CP comparison → %s", out_path)


# ==============================================================================
# Script entry point
# ==============================================================================

if __name__ == "__main__":
    from src.experiments_wp import _setup_logging, _load_all_datasets

    _setup_logging()
    np.random.seed(RANDOM_STATE)
    logger.info("=" * 60)
    logger.info("CROSS-PROJECT EXPERIMENT  started %s", datetime.now().isoformat())
    logger.info("=" * 60)

    datasets = _load_all_datasets()
    if not datasets:
        logger.error("No datasets found. Run data/download_data.py first.")
        sys.exit(1)

    run_all_cp_experiments(datasets)

    # Opt-in: cross-family CP (Jureczko↔AEEEM↔NASA).  Set
    # SDP_RUN_CFCP=1 to enable; this adds ~10–15 min to the run.
    if os.environ.get("SDP_RUN_CFCP", "0") == "1":
        logger.info("-" * 60)
        logger.info("CROSS-FAMILY CP started")
        run_cross_family_cp(datasets)
        logger.info("CROSS-FAMILY CP completed")

    logger.info("=" * 60)
    logger.info("CROSS-PROJECT EXPERIMENT  completed %s", datetime.now().isoformat())
    logger.info("=" * 60)
