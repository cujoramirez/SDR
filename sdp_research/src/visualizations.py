"""
visualizations.py — Publication-ready figures for the SDP research paper.

Generates
---------
1. Model comparison box plots (RQ3)
2. Performance heatmap — dataset × model (overview)
3. WP vs CP violin comparison (RQ4)
4. Critical Difference diagrams from Friedman / Nemenyi (RQ2, RQ3)
5. Feature correlation heatmap (exploratory)
6. Dataset characteristics summary chart
7. Multi-metric radar chart (model comparison)
8. Ranking table CSV

Can be executed as a script:
    ``python -m src.visualizations``

Author: SDP Research Pipeline
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch

from src.config import (
    ALPHA,
    FIGURES_DIR,
    PROCESSED_DIR,
    RESULTS_DIR,
    LOG_DATEFMT,
    LOG_FILE,
    LOG_FORMAT,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────
# Consistent styling
# ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})
PALETTE = sns.color_palette("Set2", 10)


# ======================================================================
# 1. Model Comparison Box Plots
# ======================================================================

def plot_model_boxplots(
    wp_raw: pd.DataFrame,
    metrics: list[str] | None = None,
    output_dir: Optional[str] = None,
) -> None:
    """
    Box plots comparing model performance distributions (ALL features,
    per-fold scores).
    """
    if metrics is None:
        metrics = ["auc_roc", "auc_pr", "mcc", "f1"]
    out = Path(output_dir or str(FIGURES_DIR))
    out.mkdir(parents=True, exist_ok=True)

    df = wp_raw[wp_raw["feature_group"] == "ALL"].copy()
    models_order = sorted(df["model"].unique())

    n = len(metrics)
    fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        if metric not in df.columns:
            continue
        sns.boxplot(
            data=df, x="model", y=metric, ax=ax,
            palette=PALETTE, order=models_order,
        )
        ax.set_title(metric.upper().replace("_", "-"))
        ax.set_xlabel("")
        ax.set_ylabel(metric.replace("_", " ").title())
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Model Performance Comparison (ALL features, per fold)",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out / "boxplot_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.savefig(out / "boxplot_model_comparison.pdf", bbox_inches="tight")
    plt.close("all")
    logger.info("Saved model comparison box plots.")


# ======================================================================
# 2. Performance Heatmap
# ======================================================================

def plot_performance_heatmap(
    wp_summary: pd.DataFrame,
    metric: str = "auc_pr_mean",
    feature_group: str = "ALL",
    output_dir: Optional[str] = None,
) -> None:
    """Heatmap: datasets (rows) × models (columns), coloured by metric."""
    out = Path(output_dir or str(FIGURES_DIR))
    out.mkdir(parents=True, exist_ok=True)

    df = wp_summary[wp_summary["feature_group"] == feature_group].copy()
    if df.empty:
        logger.warning("No data for feature_group=%s — skipping heatmap.", feature_group)
        return

    pivot = df.pivot_table(
        index="dataset", columns="model", values=metric, aggfunc="mean",
    ).sort_index()

    fig, ax = plt.subplots(
        figsize=(max(6, len(pivot.columns) * 1.2), max(4, len(pivot) * 0.45)),
    )
    sns.heatmap(
        pivot, annot=True, fmt=".3f", cmap="RdYlGn", ax=ax,
        linewidths=0.5, vmin=0, vmax=1,
        cbar_kws={"label": metric.replace("_", " ").title()},
    )
    ax.set_title(
        f"Performance Heatmap — {metric.replace('_', ' ').title()} "
        f"({feature_group} features)",
        fontsize=13, fontweight="bold",
    )
    ax.set_ylabel("Dataset")
    ax.set_xlabel("Model")
    plt.tight_layout()

    fname = f"heatmap_performance_{feature_group}_{metric}"
    plt.savefig(out / f"{fname}.png", dpi=150, bbox_inches="tight")
    plt.savefig(out / f"{fname}.pdf", bbox_inches="tight")
    plt.close("all")
    logger.info("Saved performance heatmap: %s", fname)


# ======================================================================
# 3. WP vs CP Violin / Box Comparison
# ======================================================================

def plot_wp_vs_cp_comparison(
    wp_raw: pd.DataFrame,
    cp_raw: pd.DataFrame,
    metric: str = "auc_pr",
    output_dir: Optional[str] = None,
) -> None:
    """
    Side-by-side violin (overall) and box (per model) comparing
    within-project and cross-project performance.
    """
    out = Path(output_dir or str(FIGURES_DIR))
    out.mkdir(parents=True, exist_ok=True)

    wp = wp_raw[["dataset", "model", "feature_group", metric]].copy()
    wp["setting"] = "Within-Project"

    cp_metric_col = metric
    if metric not in cp_raw.columns and f"{metric}" in cp_raw.columns:
        cp_metric_col = metric

    cp = cp_raw[["test_dataset", "model", "feature_group", cp_metric_col]].copy()
    cp = cp.rename(columns={"test_dataset": "dataset", cp_metric_col: metric})
    cp["setting"] = "Cross-Project"

    combined = pd.concat([wp, cp], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: overall violin
    sns.violinplot(
        data=combined, x="setting", y=metric, ax=axes[0],
        palette=["#66c2a5", "#fc8d62"], inner="box", cut=0,
    )
    axes[0].set_title("Overall Distribution")
    axes[0].set_xlabel("")
    axes[0].set_ylabel(metric.replace("_", " ").title())
    axes[0].grid(axis="y", alpha=0.3)

    # Right: by model
    sns.boxplot(
        data=combined, x="model", y=metric, hue="setting",
        ax=axes[1], palette=["#66c2a5", "#fc8d62"],
    )
    axes[1].set_title("By Model")
    axes[1].set_xlabel("")
    axes[1].set_ylabel(metric.replace("_", " ").title())
    axes[1].legend(title="Setting", loc="lower left")
    axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Within-Project vs Cross-Project Performance",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out / "violin_wp_vs_cp.png", dpi=150, bbox_inches="tight")
    plt.savefig(out / "violin_wp_vs_cp.pdf", bbox_inches="tight")
    plt.close("all")
    logger.info("Saved WP vs CP comparison plots.")


# ======================================================================
# 4. Critical Difference Diagram (Demšar 2006)
# ======================================================================

def _find_cliques(
    sorted_names: list[str],
    sorted_ranks: list[float],
    cd: float,
) -> list[list[str]]:
    """
    Find maximal groups of classifiers whose rank difference < CD.

    Each clique represents a set of classifiers that are NOT
    significantly different from one another according to Nemenyi.
    """
    n = len(sorted_names)
    groups: list[list[str]] = []

    for i in range(n - 1):
        clique = [sorted_names[i]]
        for j in range(i + 1, n):
            if sorted_ranks[j] - sorted_ranks[i] < cd:
                clique.append(sorted_names[j])
            else:
                break
        if len(clique) > 1:
            is_subset = any(set(clique).issubset(set(g)) for g in groups)
            if not is_subset:
                groups = [g for g in groups if not set(g).issubset(set(clique))]
                groups.append(clique)

    return groups


def plot_critical_difference(
    avg_ranks: dict[str, float],
    cd: float,
    n_datasets: int,
    alpha: float = 0.05,
    title: str = "Critical Difference Diagram",
    output_path: Optional[str] = None,
) -> None:
    """
    Demšar (2006) style Critical Difference diagram.

    Parameters
    ----------
    avg_ranks : dict
        ``{classifier_name: average_rank}`` (lower rank = better).
    cd : float
        Nemenyi Critical Difference value.
    n_datasets : int
        Number of datasets used in the Friedman test.
    alpha : float
    title : str
    output_path : str, optional
    """
    if output_path is None:
        output_path = str(FIGURES_DIR / "cd_diagram.png")

    k = len(avg_ranks)
    sorted_items = sorted(avg_ranks.items(), key=lambda x: x[1])
    sorted_names = [item[0] for item in sorted_items]
    sorted_ranks = [item[1] for item in sorted_items]

    fig_width = max(8, k * 2.2)
    fig_height = max(3.5, 2.0 + k * 0.3)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.set_xlim(0.5, k + 0.5)
    ax.set_ylim(-0.1, 1.3)
    ax.axis("off")

    # ── Main rank axis at y = 0.75 ──
    axis_y = 0.75
    ax.hlines(axis_y, 1, k, colors="black", linewidth=1.5)
    for i in range(1, k + 1):
        ax.vlines(i, axis_y - 0.02, axis_y + 0.02, colors="black", linewidth=1)
        ax.text(i, axis_y + 0.04, str(i), ha="center", va="bottom",
                fontsize=10, fontweight="bold")

    # ── CD bar ──
    cd_y = axis_y + 0.12
    ax.plot([1, 1 + cd], [cd_y, cd_y], "k-", linewidth=3)
    ax.plot([1, 1], [cd_y - 0.015, cd_y + 0.015], "k-", linewidth=2)
    ax.plot([1 + cd, 1 + cd], [cd_y - 0.015, cd_y + 0.015], "k-", linewidth=2)
    ax.text(
        (2 + cd) / 2, cd_y + 0.025,
        f"CD = {cd:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
    )

    # ── Place classifier names (left half / right half) ──
    half = (k + 1) // 2
    spacing = min(0.10, 0.55 / max(half, 1))

    for idx, (name, rank) in enumerate(sorted_items):
        if idx < half:
            y_text = axis_y - 0.06 - idx * spacing
            ax.plot([rank, rank], [axis_y, y_text + 0.01], "k-", linewidth=0.8)
            ax.plot([rank, 0.7], [y_text, y_text], "k-", linewidth=0.8)
            ax.text(
                0.65, y_text, f"{name} ({rank:.2f})",
                ha="right", va="center", fontsize=10,
            )
        else:
            j = idx - half
            y_text = axis_y - 0.06 - j * spacing
            ax.plot([rank, rank], [axis_y, y_text + 0.01], "k-", linewidth=0.8)
            ax.plot([rank, k + 0.3], [y_text, y_text], "k-", linewidth=0.8)
            ax.text(
                k + 0.35, y_text, f"({rank:.2f}) {name}",
                ha="left", va="center", fontsize=10,
            )

    # ── Non-significant clique bars ──
    cliques = _find_cliques(sorted_names, sorted_ranks, cd)
    bar_base = -0.02
    bar_spacing = 0.05
    for c_idx, clique in enumerate(cliques):
        min_r = min(avg_ranks[nm] for nm in clique)
        max_r = max(avg_ranks[nm] for nm in clique)
        bar_y = bar_base - c_idx * bar_spacing
        ax.plot(
            [min_r, max_r], [bar_y, bar_y],
            "k-", linewidth=4, solid_capstyle="round",
        )

    ax.set_title(title, fontsize=12, fontweight="bold", y=1.08)

    out_path = Path(output_path)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close("all")
    logger.info("Saved CD diagram: %s", out_path.name)


# ======================================================================
# 5. Feature Correlation Heatmap
# ======================================================================

def plot_feature_correlation(output_dir: Optional[str] = None) -> None:
    """
    Spearman correlation heatmap for the largest dataset in each family.
    """
    out = Path(output_dir or str(FIGURES_DIR))
    out.mkdir(parents=True, exist_ok=True)

    from src.experiments_wp import _load_all_datasets

    datasets = _load_all_datasets()
    if not datasets:
        logger.warning("No datasets available for correlation plot.")
        return

    # One per family
    families: dict[str, dict] = {}
    for name, (X, y, ds_type, loc_col) in datasets.items():
        families.setdefault(ds_type, {})[name] = (X, y, ds_type, loc_col)

    for family, ds_dict in families.items():
        largest = max(ds_dict, key=lambda n: ds_dict[n][0].shape[0])
        X = ds_dict[largest][0]

        corr = X.corr(method="spearman")
        fig, ax = plt.subplots(
            figsize=(max(8, len(corr) * 0.5), max(6, len(corr) * 0.4)),
        )
        mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(
            corr, mask=mask,
            annot=len(corr) <= 22, fmt=".2f",
            cmap="RdBu_r", center=0, ax=ax, linewidths=0.3,
            vmin=-1, vmax=1,
            cbar_kws={"label": "Spearman ρ"},
        )
        ax.set_title(
            f"Feature Correlation — {largest} ({family})",
            fontsize=13, fontweight="bold",
        )
        plt.tight_layout()
        fname = f"feature_correlation_{family}_{largest}"
        plt.savefig(out / f"{fname}.png", dpi=150, bbox_inches="tight")
        plt.savefig(out / f"{fname}.pdf", bbox_inches="tight")
        plt.close("all")
        logger.info("Saved feature correlation heatmap for %s (%s).", largest, family)


# ======================================================================
# 6. Dataset Characteristics Summary
# ======================================================================

def plot_dataset_summary(
    inventory_path: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> None:
    """Horizontal bar chart of dataset sizes and defect rates."""
    if inventory_path is None:
        inventory_path = str(PROCESSED_DIR / "data_inventory.csv")
    out = Path(output_dir or str(FIGURES_DIR))
    out.mkdir(parents=True, exist_ok=True)

    if not Path(inventory_path).exists():
        logger.warning("Data inventory not found: %s", inventory_path)
        return

    inv = pd.read_csv(inventory_path).sort_values("source")

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16, max(5, len(inv) * 0.35)),
    )

    # Colour per source
    unique_src = inv["source"].unique()
    src_palette = {s: PALETTE[i] for i, s in enumerate(unique_src)}
    colours = inv["source"].map(src_palette)

    # Left: # samples
    ax1.barh(inv["dataset_name"], inv["n_samples"], color=colours, edgecolor="white")
    ax1.set_xlabel("Number of Samples")
    ax1.set_title("Dataset Size", fontweight="bold")
    ax1.invert_yaxis()
    for idx, val in enumerate(inv["n_samples"]):
        ax1.text(val + 20, idx, str(int(val)), va="center", fontsize=8)

    # Right: defect rate
    ax2.barh(
        inv["dataset_name"], inv["defect_rate"] * 100,
        color=colours, edgecolor="white",
    )
    ax2.set_xlabel("Defect Rate (%)")
    ax2.set_title("Class Distribution", fontweight="bold")
    ax2.invert_yaxis()
    ax2.axvline(50, color="red", linestyle="--", alpha=0.5, label="50 %")
    ax2.legend()
    for idx, val in enumerate(inv["defect_rate"] * 100):
        ax2.text(val + 0.5, idx, f"{val:.1f}%", va="center", fontsize=8)

    handles = [Patch(facecolor=src_palette[s], label=s) for s in unique_src]
    fig.legend(
        handles=handles, loc="upper center", ncol=len(unique_src),
        bbox_to_anchor=(0.5, 1.02), fontsize=9,
    )
    plt.tight_layout()
    plt.savefig(out / "dataset_characteristics.png", dpi=150, bbox_inches="tight")
    plt.savefig(out / "dataset_characteristics.pdf", bbox_inches="tight")
    plt.close("all")
    logger.info("Saved dataset characteristics chart.")


# ======================================================================
# 7. Multi-metric Radar Chart
# ======================================================================

def plot_metric_radar(
    wp_summary: pd.DataFrame,
    feature_group: str = "ALL",
    output_dir: Optional[str] = None,
) -> None:
    """Radar chart comparing models across seven metrics."""
    out = Path(output_dir or str(FIGURES_DIR))
    out.mkdir(parents=True, exist_ok=True)

    metrics = [
        "auc_roc_mean", "auc_pr_mean", "f1_mean", "mcc_mean",
        "precision_mean", "recall_mean", "balanced_accuracy_mean",
    ]
    labels = [
        "AUC-ROC", "AUC-PR", "F1", "MCC",
        "Precision", "Recall", "Bal. Accuracy",
    ]

    df = wp_summary[wp_summary["feature_group"] == feature_group].copy()
    models = sorted(df["model"].unique())

    model_scores: dict[str, list[float]] = {}
    for model in models:
        m_df = df[df["model"] == model]
        scores: list[float] = []
        for metric in metrics:
            if metric not in m_df.columns:
                scores.append(0.0)
                continue
            val = m_df[metric].mean()
            # Normalise MCC from [-1, 1] → [0, 1]
            if metric == "mcc_mean":
                val = (val + 1) / 2
            scores.append(float(val))
        model_scores[model] = scores

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for idx, (model, scores) in enumerate(model_scores.items()):
        values = scores + scores[:1]
        ax.plot(
            angles, values, "o-", linewidth=2, label=model,
            color=PALETTE[idx], markersize=5,
        )
        ax.fill(angles, values, alpha=0.1, color=PALETTE[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title(
        f"Multi-Metric Model Comparison ({feature_group} features)",
        fontsize=13, fontweight="bold", y=1.08,
    )
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    plt.tight_layout()
    plt.savefig(out / "radar_model_comparison.png", dpi=150, bbox_inches="tight")
    plt.savefig(out / "radar_model_comparison.pdf", bbox_inches="tight")
    plt.close("all")
    logger.info("Saved multi-metric radar chart.")


# ======================================================================
# 8. Ranking Table
# ======================================================================

def generate_ranking_table(
    wp_summary: pd.DataFrame,
    metric: str = "auc_pr_mean",
    output_dir: Optional[str] = None,
) -> pd.DataFrame:
    """Generate a ranked summary table of model × feature-group combos."""
    out = Path(output_dir or str(RESULTS_DIR))
    out.mkdir(parents=True, exist_ok=True)

    ranking = (
        wp_summary.groupby(["model", "feature_group"])[metric]
        .agg(["mean", "std", "count"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    ranking.columns = [
        "model", "feature_group",
        f"{metric}_mean", f"{metric}_std", "n_datasets",
    ]
    ranking["rank"] = range(1, len(ranking) + 1)

    ranking.to_csv(out / "ranking_table.csv", index=False)
    logger.info("Saved ranking table.")
    return ranking


# ======================================================================
# Master generator
# ======================================================================

def generate_all_visualizations(output_dir: Optional[str] = None) -> None:
    """Generate all research-paper figures and tables."""
    out = Path(output_dir or str(FIGURES_DIR))

    wp_raw_path = RESULTS_DIR / "wp_results_raw.csv"
    wp_summary_path = RESULTS_DIR / "wp_results_summary.csv"
    cp_raw_path = RESULTS_DIR / "cp_results_raw.csv"

    if not wp_raw_path.exists():
        logger.error("WP raw results not found. Run experiments first.")
        return

    wp_raw = pd.read_csv(wp_raw_path)
    wp_summary = pd.read_csv(wp_summary_path) if wp_summary_path.exists() else None
    cp_raw = pd.read_csv(cp_raw_path) if cp_raw_path.exists() else None

    # 1. Box plots
    logger.info("Generating model comparison box plots …")
    plot_model_boxplots(wp_raw, output_dir=str(out))

    # 2. Performance heatmap
    if wp_summary is not None:
        logger.info("Generating performance heatmap …")
        plot_performance_heatmap(wp_summary, output_dir=str(out))

    # 3. WP vs CP comparison
    if cp_raw is not None:
        logger.info("Generating WP vs CP violin/box comparison …")
        plot_wp_vs_cp_comparison(wp_raw, cp_raw, output_dir=str(out))

    # 4. CD diagrams
    from src.stats import friedman_nemenyi_test

    if wp_summary is not None:
        logger.info("Generating Critical Difference diagrams …")
        # Model comparison (ALL features)
        fr_model = friedman_nemenyi_test(
            wp_summary, group_col="model", feature_group="ALL",
        )
        if "error" not in fr_model:
            plot_critical_difference(
                avg_ranks=fr_model["avg_ranks"],
                cd=fr_model["cd"],
                n_datasets=fr_model["n_datasets"],
                title=(
                    f"Model Comparison — Friedman p = "
                    f"{fr_model['friedman_p']:.4f}"
                ),
                output_path=str(out / "cd_diagram_models.png"),
            )
        else:
            logger.warning("CD model diagram skipped: %s", fr_model.get("error"))

        # Feature-group comparison (best model, exclude PROC)
        mcol = "auc_pr_mean" if "auc_pr_mean" in wp_summary.columns else "auc_pr"
        best_mdl = wp_summary.groupby("model")[mcol].median().idxmax()
        fg_df = wp_summary[wp_summary["feature_group"] != "PROC"]
        fr_fg = friedman_nemenyi_test(
            fg_df, group_col="feature_group", feature_group=None,
            model=best_mdl,
        )
        if "error" not in fr_fg:
            plot_critical_difference(
                avg_ranks=fr_fg["avg_ranks"],
                cd=fr_fg["cd"],
                n_datasets=fr_fg["n_datasets"],
                title=(
                    f"Feature-Group Comparison (model={best_mdl}) — "
                    f"Friedman p = {fr_fg['friedman_p']:.4f}"
                ),
                output_path=str(out / "cd_diagram_features.png"),
            )
        else:
            logger.warning("CD feature diagram skipped: %s", fr_fg.get("error"))

    # 5. Feature correlation
    logger.info("Generating feature correlation heatmaps …")
    plot_feature_correlation(output_dir=str(out))

    # 6. Dataset summary
    logger.info("Generating dataset characteristics chart …")
    plot_dataset_summary(output_dir=str(out))

    # 7. Radar chart
    if wp_summary is not None:
        logger.info("Generating multi-metric radar chart …")
        plot_metric_radar(wp_summary, output_dir=str(out))

    # 8. Ranking table
    if wp_summary is not None:
        logger.info("Generating ranking table …")
        generate_ranking_table(wp_summary)

    logger.info("All visualizations generated successfully!")


# ======================================================================
# Script entry point
# ======================================================================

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
    logger.info("VISUALIZATION GENERATION  started %s", datetime.now().isoformat())
    logger.info("=" * 60)

    generate_all_visualizations()

    logger.info("=" * 60)
    logger.info("VISUALIZATION GENERATION  completed %s", datetime.now().isoformat())
    logger.info("=" * 60)
