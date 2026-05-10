"""
shap_analysis.py — SHAP-based model interpretation for the
best-performing configuration.

Generates beeswarm plots per dataset and a cross-dataset feature
importance heatmap (the key thesis interpretation figure).

Can be executed as a script:
    ``python -m src.shap_analysis``

Author: SDP Research Pipeline
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend for headless environments

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from src.config import (
    FIGURES_DIR,
    OUTER_N_JOBS,
    PARAM_GRIDS,
    RANDOM_STATE,
    RESULTS_DIR,
    LOG_FILE,
    LOG_FORMAT,
    LOG_DATEFMT,
)
from src.features import get_feature_groups
from src.models import get_all_pipelines
from src.preprocess import Preprocessor

logger = logging.getLogger(__name__)


# ==============================================================================
# SHAP value computation
# ==============================================================================


def compute_shap_values(
    model_pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    model_name: str,
) -> shap.Explanation:
    """
    Compute SHAP values for a fitted pipeline.

    Parameters
    ----------
    model_pipeline : fitted imblearn Pipeline
        Must already be fitted.
    X_train : pd.DataFrame
        Training data (preprocessed) used as background for the explainer.
    X_test : pd.DataFrame
        Test data to explain.
    model_name : str
        ``'LR'``, ``'RF'``, or ``'GBT'``.

    Returns
    -------
    shap.Explanation
    """
    # Extract the classifier step from the pipeline
    clf = model_pipeline.named_steps["clf"]

    # For LR: the pipeline also includes a scaler — we need the
    # already-scaled X_train / X_test (passed in preprocessed).
    if model_name == "LR":
        # Linear explainer
        explainer = shap.LinearExplainer(clf, X_train)
        sv = explainer.shap_values(X_test)
    else:
        # Tree explainer for RF / GBT
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X_test)
        # TreeExplainer for binary classification may return list of 2 arrays
        # OR a 3D array (n_samples, n_features, n_classes) in newer SHAP;
        # take the positive-class array.
        if isinstance(sv, list):
            sv = sv[1]
        elif isinstance(sv, np.ndarray) and sv.ndim == 3:
            sv = sv[:, :, 1]

    # Resolve base value for positive class
    ev = explainer.expected_value
    if isinstance(ev, np.ndarray):
        ev = float(ev[1]) if ev.size > 1 else float(ev[0])
    elif not np.isscalar(ev):
        ev = float(ev)

    explanation = shap.Explanation(
        values=sv,
        base_values=np.full(sv.shape[0], ev),
        data=X_test.values,
        feature_names=list(X_test.columns),
    )
    return explanation


# ==============================================================================
# Plotting
# ==============================================================================


def plot_beeswarm(
    shap_values: shap.Explanation,
    feature_names: list[str],
    dataset_name: str,
    model_name: str,
    feature_group: str,
    defect_rate: float = 0.0,
    n_samples: int = 0,
    output_dir: Optional[str] = None,
) -> None:
    """
    Save a SHAP beeswarm plot as PNG and PDF.

    Parameters
    ----------
    shap_values : shap.Explanation
    feature_names : list[str]
    dataset_name, model_name, feature_group : str
    defect_rate : float
    n_samples : int
    output_dir : str, optional
    """
    if output_dir is None:
        output_dir = str(FIGURES_DIR)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, max(4, len(feature_names) * 0.35)))
    shap.plots.beeswarm(shap_values, show=False, max_display=20)
    plt.title(
        f"{dataset_name} | {model_name} | {feature_group}\n"
        f"n={n_samples}  defect_rate={defect_rate:.1%}",
        fontsize=11,
    )
    plt.tight_layout()
    base = f"shap_beeswarm_{dataset_name}_{model_name}_{feature_group}"
    plt.savefig(out / f"{base}.png", dpi=150, bbox_inches="tight")
    plt.savefig(out / f"{base}.pdf", bbox_inches="tight")
    plt.close("all")
    logger.info("Saved beeswarm: %s", base)


def plot_feature_importance_comparison(
    shap_results: dict[str, shap.Explanation],
    top_n: int = 10,
    output_dir: Optional[str] = None,
) -> None:
    """
    Cross-dataset heatmap of mean |SHAP| per feature.

    Parameters
    ----------
    shap_results : dict
        ``{dataset_name: shap.Explanation}``.
    top_n : int
        Number of features to display.
    output_dir : str, optional
    """
    if output_dir is None:
        output_dir = str(FIGURES_DIR)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Build importance matrix
    all_feats: set[str] = set()
    for sv in shap_results.values():
        all_feats.update(sv.feature_names)

    rows: list[dict] = []
    for ds_name, sv in shap_results.items():
        vals = np.abs(sv.values)
        # Ensure 2-D (n_samples, n_features); squeeze extra dims if any
        if vals.ndim == 3:
            vals = vals[:, :, 1] if vals.shape[2] == 2 else vals[:, :, 0]
        mean_abs = vals.mean(axis=0)
        row = {"dataset": ds_name}
        for i, fname in enumerate(sv.feature_names):
            row[fname] = float(mean_abs[i])
        rows.append(row)

    imp_df = pd.DataFrame(rows).set_index("dataset").fillna(0)

    # Top N features by average importance across datasets
    avg_imp = imp_df.mean(axis=0).sort_values(ascending=False)
    top_feats = avg_imp.head(top_n).index.tolist()
    plot_df = imp_df[top_feats]

    fig, ax = plt.subplots(figsize=(max(8, top_n * 0.8), max(4, len(shap_results) * 0.6)))
    sns.heatmap(
        plot_df,
        annot=True,
        fmt=".3f",
        cmap="YlOrRd",
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title("Mean |SHAP| — Top Features Across Datasets", fontsize=13)
    ax.set_ylabel("Dataset")
    ax.set_xlabel("Feature")
    plt.tight_layout()
    plt.savefig(out / "shap_cross_dataset_heatmap.png", dpi=150, bbox_inches="tight")
    plt.savefig(out / "shap_cross_dataset_heatmap.pdf", bbox_inches="tight")
    plt.close("all")
    logger.info("Saved cross-dataset SHAP heatmap.")


# ==============================================================================
# End-to-end runner
# ==============================================================================


def run_shap_for_best_model(
    wp_results: pd.DataFrame,
    datasets: dict,
    output_dir: Optional[str] = None,
) -> None:
    """
    1. Identify the best (model, feature_group) by median AUC-PR.
    2. For each dataset: retrain on full data, compute SHAP, plot.
    3. Generate the cross-dataset heatmap.

    Parameters
    ----------
    wp_results : pd.DataFrame
        WP summary table (with ``auc_pr_mean`` column).
    datasets : dict
        ``{name: (X, y, dataset_type, loc_col)}``.
    output_dir : str, optional
    """
    if output_dir is None:
        output_dir = str(FIGURES_DIR)

    metric_col = "auc_pr_mean" if "auc_pr_mean" in wp_results.columns else "auc_pr"

    # Find best (model, feature_group)
    best_row = (
        wp_results.groupby(["model", "feature_group"])[metric_col]
        .median()
        .reset_index()
        .sort_values(metric_col, ascending=False)
        .iloc[0]
    )
    best_model = best_row["model"]
    best_fg = best_row["feature_group"]
    logger.info(
        "Best configuration: %s + %s (median %s = %.4f)",
        best_model, best_fg, metric_col, best_row[metric_col],
    )

    pipelines = get_all_pipelines()
    pipe_template = pipelines[best_model]
    param_grid = PARAM_GRIDS[best_model]

    shap_results: dict[str, shap.Explanation] = {}

    for ds_name, (X, y, ds_type, loc_col) in datasets.items():
        target_col = y.name if hasattr(y, "name") and y.name else "target"
        df_tmp = X.copy()
        df_tmp[target_col] = y
        groups = get_feature_groups(df_tmp, ds_type, target_col)

        grp_cols = groups.get(best_fg)
        if grp_cols is None:
            logger.warning(
                "Feature group %s not available for %s — skipping SHAP.",
                best_fg, ds_name,
            )
            continue

        X_sub = X[grp_cols].copy()
        pp = Preprocessor()
        X_pp = pp.fit_transform(X_sub)

        from copy import deepcopy
        from sklearn.model_selection import GridSearchCV, StratifiedKFold

        inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        pipe = deepcopy(pipe_template)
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
            grid.fit(X_pp, y)
        except Exception as exc:
            logger.error("SHAP: training failed for %s: %s", ds_name, exc)
            continue

        best_pipe = grid.best_estimator_

        try:
            sv = compute_shap_values(best_pipe, X_pp, X_pp, best_model)
            shap_results[ds_name] = sv

            plot_beeswarm(
                shap_values=sv,
                feature_names=grp_cols,
                dataset_name=ds_name,
                model_name=best_model,
                feature_group=best_fg,
                defect_rate=y.mean(),
                n_samples=len(y),
                output_dir=output_dir,
            )
        except Exception as exc:
            logger.error("SHAP plot failed for %s: %s", ds_name, exc)

    # Cross-dataset heatmap
    if shap_results:
        plot_feature_importance_comparison(shap_results, top_n=10, output_dir=output_dir)
    else:
        logger.warning("No SHAP results available for heatmap.")


# ==============================================================================
# Script entry point
# ==============================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATEFMT,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(str(LOG_FILE), mode="a", encoding="utf-8"),
        ],
    )
    logger.info("=" * 60)
    logger.info("SHAP ANALYSIS  started %s", datetime.now().isoformat())
    logger.info("=" * 60)

    from src.experiments_wp import _load_all_datasets

    wp_path = RESULTS_DIR / "wp_results_summary.csv"
    if not wp_path.exists():
        logger.error("WP summary not found. Run experiments_wp.py first.")
        sys.exit(1)

    wp = pd.read_csv(wp_path)
    datasets = _load_all_datasets()

    if not datasets:
        logger.error("No datasets found. Run download_data.py first.")
        sys.exit(1)

    run_shap_for_best_model(wp, datasets)

    logger.info("=" * 60)
    logger.info("SHAP ANALYSIS  completed %s", datetime.now().isoformat())
    logger.info("=" * 60)
