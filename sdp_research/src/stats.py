"""
stats.py — Statistical hypothesis testing for model and feature
group comparisons.

Tests used
----------
* **Wilcoxon signed-rank test** — non-parametric paired comparison
  suitable for small sample sizes (number of datasets).
* **Cliff's delta** — effect-size measure that is robust to outliers
  and does not assume normality.

Can be executed as a script:
    ``python -m src.stats``

Author: SDP Research Pipeline
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon as scipy_wilcoxon

from src.config import ALPHA, CLIFF_THRESHOLDS, RESULTS_DIR, LOG_FORMAT, LOG_DATEFMT, LOG_FILE

logger = logging.getLogger(__name__)


# ==============================================================================
# Friedman + Nemenyi (omnibus multi-classifier comparison)
# ==============================================================================


def friedman_nemenyi_test(
    results_df: pd.DataFrame,
    group_col: str = "model",
    dataset_col: str = "dataset",
    metric: str = "auc_pr",
    feature_group: Optional[str] = "ALL",
    model: Optional[str] = None,
    alpha: float = ALPHA,
) -> dict:
    """
    Friedman omnibus test followed by Nemenyi post-hoc Critical
    Difference.

    The Friedman test is the non-parametric equivalent of repeated-measures
    ANOVA and is the recommended approach for comparing K > 2 classifiers
    across multiple datasets (Dem\u0161ar 2006).

    Parameters
    ----------
    results_df : pd.DataFrame
        WP summary with one row per (dataset, feature_group, model).
    group_col : str
        Column to compare across (``'model'`` or ``'feature_group'``).
    dataset_col : str
        Column identifying blocks (datasets).
    metric : str
        Performance metric name.
    feature_group : str, optional
        Filter to a single feature group.  Use ``None`` to include all.
    model : str, optional
        Filter to a single model (useful when comparing feature groups).
    alpha : float
        Significance level.

    Returns
    -------
    dict
        Keys: ``friedman_stat``, ``friedman_p``, ``significant``,
        ``n_datasets``, ``n_classifiers``, ``avg_ranks``, ``cd``, ``alpha``.
        On failure: ``{"error": "..."}``, with no other keys.
    """
    metric_col = f"{metric}_mean" if f"{metric}_mean" in results_df.columns else metric

    df = results_df.copy()
    if feature_group is not None:
        df = df[df["feature_group"] == feature_group]
    if model is not None:
        df = df[df["model"] == model]

    # Pivot: datasets (rows) \u00d7 groups (columns)
    pivot = df.pivot_table(
        index=dataset_col,
        columns=group_col,
        values=metric_col,
        aggfunc="mean",
    ).dropna()

    n_datasets, n_groups = pivot.shape

    if n_datasets < 3:
        return {"error": f"Too few datasets ({n_datasets}) for Friedman (need \u2265 3)."}
    if n_groups < 3:
        return {"error": f"Too few groups ({n_groups}) for Friedman (need \u2265 3)."}

    from scipy.stats import friedmanchisquare, studentized_range

    stat, p = friedmanchisquare(*[pivot[col].values for col in pivot.columns])

    # Average ranks (higher score \u2192 rank 1 = best)
    ranks = pivot.rank(axis=1, ascending=False)
    avg_ranks = ranks.mean().to_dict()

    # Nemenyi Critical Difference
    q_alpha = studentized_range.ppf(1 - alpha, n_groups, np.inf)
    cd = (q_alpha / np.sqrt(2)) * np.sqrt(
        n_groups * (n_groups + 1) / (6 * n_datasets)
    )

    result = {
        "friedman_stat": float(stat),
        "friedman_p": float(p),
        "significant": bool(p < alpha),
        "n_datasets": n_datasets,
        "n_classifiers": n_groups,
        "avg_ranks": avg_ranks,
        "cd": float(cd),
        "alpha": alpha,
    }

    logger.info(
        "Friedman test (%s by %s, fg=%s, model=%s): \u03c7\u00b2=%.3f, p=%.6f, CD=%.3f",
        metric, group_col, feature_group, model, stat, p, cd,
    )
    for name, rank in sorted(avg_ranks.items(), key=lambda x: x[1]):
        logger.info("  %s: avg rank = %.3f", name, rank)

    return result


# ==============================================================================
# Core test functions
# ==============================================================================


def wilcoxon_test(
    scores_a: list[float],
    scores_b: list[float],
    alpha: float = ALPHA,
) -> dict:
    """
    Paired Wilcoxon signed-rank test.

    Parameters
    ----------
    scores_a, scores_b : list[float]
        Matched performance scores (one per dataset).
    alpha : float
        Significance level.

    Returns
    -------
    dict
        ``{statistic, p_value, significant}``
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)

    diff = a - b
    if np.all(diff == 0):
        logger.warning("All differences are zero — Wilcoxon returns p = 1.0.")
        return {"statistic": 0.0, "p_value": 1.0, "significant": False}

    # Remove zero differences  (scipy ≥ 1.9 handles this, but be explicit)
    nonzero = diff != 0
    if nonzero.sum() < 2:
        return {"statistic": 0.0, "p_value": 1.0, "significant": False}

    try:
        stat, p = scipy_wilcoxon(a[nonzero], b[nonzero], alternative="two-sided")
    except ValueError as exc:
        logger.warning("Wilcoxon failed: %s", exc)
        return {"statistic": np.nan, "p_value": np.nan, "significant": False}

    return {
        "statistic": float(stat),
        "p_value": float(p),
        "significant": bool(p < alpha),
    }


def cliff_delta(
    scores_a: list[float],
    scores_b: list[float],
) -> dict:
    """
    Cliff's delta (non-parametric effect size).

    Uses the ``cliffs_delta`` package if available; otherwise computes
    the statistic manually.

    Parameters
    ----------
    scores_a, scores_b : list[float]

    Returns
    -------
    dict
        ``{delta, magnitude}``  where *magnitude* is one of
        ``'negligible'``, ``'small'``, ``'medium'``, ``'large'``.
    """
    try:
        from cliffs_delta import cliffs_delta as _cd

        d, mag = _cd(scores_a, scores_b)
        return {"delta": float(d), "magnitude": mag}
    except ImportError:
        pass

    # Manual computation
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    n_a, n_b = len(a), len(b)
    if n_a == 0 or n_b == 0:
        return {"delta": 0.0, "magnitude": "negligible"}
    more = sum(1 for ai in a for bi in b if ai > bi)
    less = sum(1 for ai in a for bi in b if ai < bi)
    d = (more - less) / (n_a * n_b)

    abs_d = abs(d)
    if abs_d < CLIFF_THRESHOLDS["negligible"]:
        mag = "negligible"
    elif abs_d < CLIFF_THRESHOLDS["small"]:
        mag = "small"
    elif abs_d < CLIFF_THRESHOLDS["medium"]:
        mag = "medium"
    else:
        mag = "large"

    return {"delta": float(d), "magnitude": mag}


# ==============================================================================
# Pairwise comparisons
# ==============================================================================


def pairwise_model_comparison(
    results_df: pd.DataFrame,
    metric: str = "auc_pr",
) -> pd.DataFrame:
    """
    Compare every pair of models using Wilcoxon + Cliff's delta.

    The input should be a **summary** table with one row per
    (dataset, feature_group, model).  The metric column is the mean
    across folds (e.g. ``auc_pr_mean``).

    Parameters
    ----------
    results_df : pd.DataFrame
    metric : str

    Returns
    -------
    pd.DataFrame
        Columns: ``model_a, model_b, feature_group, metric,
        wilcoxon_stat, p_value, significant, cliff_delta,
        magnitude, winner``
    """
    metric_col = f"{metric}_mean" if f"{metric}_mean" in results_df.columns else metric

    models = sorted(results_df["model"].unique())
    feature_groups = sorted(results_df["feature_group"].unique())
    rows: list[dict] = []

    for fg in feature_groups:
        fg_df = results_df[results_df["feature_group"] == fg]
        for m_a, m_b in combinations(models, 2):
            scores_a = _extract_scores(fg_df, m_a, metric_col)
            scores_b = _extract_scores(fg_df, m_b, metric_col)

            if len(scores_a) < 2 or len(scores_b) < 2:
                logger.warning(
                    "Too few scores for %s vs %s in %s — skipping.", m_a, m_b, fg
                )
                continue

            # Align on dataset name
            common_ds = sorted(
                set(fg_df[fg_df["model"] == m_a]["dataset"])
                & set(fg_df[fg_df["model"] == m_b]["dataset"])
            )
            sa = [
                fg_df[(fg_df["model"] == m_a) & (fg_df["dataset"] == d)][
                    metric_col
                ].values[0]
                for d in common_ds
            ]
            sb = [
                fg_df[(fg_df["model"] == m_b) & (fg_df["dataset"] == d)][
                    metric_col
                ].values[0]
                for d in common_ds
            ]

            wt = wilcoxon_test(sa, sb)
            cd = cliff_delta(sa, sb)

            winner = "tie"
            if wt["significant"]:
                winner = m_a if np.mean(sa) > np.mean(sb) else m_b

            rows.append(
                {
                    "model_a": m_a,
                    "model_b": m_b,
                    "feature_group": fg,
                    "metric": metric,
                    "n_datasets": len(common_ds),
                    "mean_a": round(np.mean(sa), 4),
                    "mean_b": round(np.mean(sb), 4),
                    "wilcoxon_stat": wt["statistic"],
                    "p_value": round(wt["p_value"], 6),
                    "significant": wt["significant"],
                    "cliff_delta": round(cd["delta"], 4),
                    "magnitude": cd["magnitude"],
                    "winner": winner,
                }
            )

    return pd.DataFrame(rows)


def pairwise_feature_comparison(
    results_df: pd.DataFrame,
    metric: str = "auc_pr",
    model: Optional[str] = None,
) -> pd.DataFrame:
    """
    Compare feature groups for a fixed model (defaults to best performer).

    Parameters
    ----------
    results_df : pd.DataFrame
    metric : str
    model : str, optional
        If ``None``, selects the model with the highest overall median.

    Returns
    -------
    pd.DataFrame
    """
    metric_col = f"{metric}_mean" if f"{metric}_mean" in results_df.columns else metric

    if model is None:
        model = (
            results_df.groupby("model")[metric_col]
            .median()
            .idxmax()
        )
        logger.info("Best model by median %s: %s", metric, model)

    df_m = results_df[results_df["model"] == model]
    feature_groups = sorted(df_m["feature_group"].unique())
    rows: list[dict] = []

    for fg_a, fg_b in combinations(feature_groups, 2):
        common_ds = sorted(
            set(df_m[df_m["feature_group"] == fg_a]["dataset"])
            & set(df_m[df_m["feature_group"] == fg_b]["dataset"])
        )
        if len(common_ds) < 2:
            continue

        sa = [
            df_m[(df_m["feature_group"] == fg_a) & (df_m["dataset"] == d)][
                metric_col
            ].values[0]
            for d in common_ds
        ]
        sb = [
            df_m[(df_m["feature_group"] == fg_b) & (df_m["dataset"] == d)][
                metric_col
            ].values[0]
            for d in common_ds
        ]

        wt = wilcoxon_test(sa, sb)
        cd = cliff_delta(sa, sb)
        winner = "tie"
        if wt["significant"]:
            winner = fg_a if np.mean(sa) > np.mean(sb) else fg_b

        rows.append(
            {
                "model": model,
                "feature_group_a": fg_a,
                "feature_group_b": fg_b,
                "metric": metric,
                "n_datasets": len(common_ds),
                "mean_a": round(np.mean(sa), 4),
                "mean_b": round(np.mean(sb), 4),
                "wilcoxon_stat": wt["statistic"],
                "p_value": round(wt["p_value"], 6),
                "significant": wt["significant"],
                "cliff_delta": round(cd["delta"], 4),
                "magnitude": cd["magnitude"],
                "winner": winner,
            }
        )

    return pd.DataFrame(rows)


# ==============================================================================
# Helpers
# ==============================================================================


def _extract_scores(
    df: pd.DataFrame, model: str, metric_col: str
) -> list[float]:
    """Return per-dataset scores for a given model."""
    sub = df[df["model"] == model]
    return sub[metric_col].dropna().tolist()


# ==============================================================================
# Report generator
# ==============================================================================


def generate_stats_report(
    wp_results: pd.DataFrame,
    cp_results: Optional[pd.DataFrame] = None,
    output_dir: Optional[str] = None,
) -> None:
    """
    Generate and save all statistical comparison tables.

    Saved files
    -----------
    * ``model_comparison_stats.csv``  (RQ3)
    * ``feature_group_stats.csv``     (RQ2)
    * ``wp_vs_cp_stats.csv``          (RQ4)

    Also prints a human-readable summary to the console.
    """
    if output_dir is None:
        output_dir = str(RESULTS_DIR)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- RQ3: model comparison ---
    mc = pairwise_model_comparison(wp_results)
    mc_path = out / "model_comparison_stats.csv"
    mc.to_csv(mc_path, index=False)
    logger.info("Saved %s", mc_path)
    print("\n===== RQ3: Pairwise Model Comparison =====")
    print(mc.to_string(index=False))

    # --- RQ2: feature group comparison ---
    fc = pairwise_feature_comparison(wp_results)
    fc_path = out / "feature_group_stats.csv"
    fc.to_csv(fc_path, index=False)
    logger.info("Saved %s", fc_path)
    print("\n===== RQ2: Pairwise Feature-Group Comparison =====")
    print(fc.to_string(index=False))

    # --- RQ3 Friedman omnibus (model comparison on ALL features) ---
    fr_model = friedman_nemenyi_test(wp_results, group_col="model", feature_group="ALL")
    if "error" not in fr_model:
        print("\n===== RQ3: Friedman + Nemenyi (Model Comparison, ALL features) =====")
        print(f"Friedman \u03c7\u00b2 = {fr_model['friedman_stat']:.3f}, "
              f"p = {fr_model['friedman_p']:.6f} "
              f"{'(significant)' if fr_model['significant'] else '(not significant)'}")
        print(f"Nemenyi CD = {fr_model['cd']:.3f}  (\u03b1 = {fr_model['alpha']})")
        print("Average ranks (lower = better):")
        for nm, rk in sorted(fr_model["avg_ranks"].items(), key=lambda x: x[1]):
            print(f"  {nm}: {rk:.3f}")

        fr_df = pd.DataFrame([
            {"classifier": nm, "avg_rank": round(rk, 4)}
            for nm, rk in sorted(fr_model["avg_ranks"].items(), key=lambda x: x[1])
        ])
        fr_df["cd"] = round(fr_model["cd"], 4)
        fr_df["friedman_p"] = round(fr_model["friedman_p"], 6)
        fr_df.to_csv(out / "friedman_model_ranks.csv", index=False)
        logger.info("Saved %s", out / "friedman_model_ranks.csv")
    else:
        logger.warning("Friedman model test skipped: %s", fr_model["error"])

    # --- RQ2 Friedman omnibus (feature group comparison) ---
    # Multi-anchor reporting (Q4=C): run the test once anchored on the
    # best-MEAN model and once on the best-MEDIAN model. If they agree,
    # both rows are identical; if they disagree, the paper reports both
    # p-values honestly rather than papering over a brittle choice.
    metric_col_fr = "auc_pr_mean" if "auc_pr_mean" in wp_results.columns else "auc_pr"
    # Exclude PROC and JIT for the same reason: both groups are
    # family-specific (PROC for AEEEM/MJ12A; JIT only for the JIT
    # family) and including them collapses the Friedman pivot under
    # .dropna() because no single dataset spans all four columns.
    # The omnibus test runs on SIZE/STAT/ALL \u2014 groups that the
    # Jureczko-CK-style families (Jureczko, NASA, BugHunter, MJ12A)
    # share.
    fg_df = wp_results[~wp_results["feature_group"].isin(["PROC", "JIT"])]

    anchor_by_mean = wp_results.groupby("model")[metric_col_fr].mean().idxmax()
    anchor_by_median = wp_results.groupby("model")[metric_col_fr].median().idxmax()
    anchors = [("mean", anchor_by_mean), ("median", anchor_by_median)]

    fg_rows: list[dict] = []
    printed_header = False
    for anchor_kind, anchor_model in anchors:
        fr_fg = friedman_nemenyi_test(
            fg_df, group_col="feature_group", feature_group=None,
            model=anchor_model,
        )
        if "error" in fr_fg:
            logger.warning(
                "Friedman feature-group test skipped (anchor=%s/%s): %s",
                anchor_kind, anchor_model, fr_fg["error"],
            )
            continue
        if not printed_header:
            print(f"\n===== RQ2: Friedman + Nemenyi (Feature Groups, multi-anchor) =====")
            printed_header = True
        print(
            f"Anchor={anchor_kind}({anchor_model}): "
            f"\u03c7\u00b2={fr_fg['friedman_stat']:.3f}, "
            f"p={fr_fg['friedman_p']:.6f}  "
            f"{'(sig)' if fr_fg['significant'] else '(not sig)'}  "
            f"CD={fr_fg['cd']:.3f}"
        )
        for nm, rk in sorted(fr_fg["avg_ranks"].items(), key=lambda x: x[1]):
            fg_rows.append({
                "feature_group": nm,
                "avg_rank": round(rk, 4),
                "cd": round(fr_fg["cd"], 4),
                "friedman_p": round(fr_fg["friedman_p"], 6),
                "anchor_kind": anchor_kind,
                "anchor_model": anchor_model,
            })

    if fg_rows:
        fg_fr_df = pd.DataFrame(fg_rows)
        fg_fr_df.to_csv(out / "friedman_feature_ranks.csv", index=False)
        logger.info("Saved %s", out / "friedman_feature_ranks.csv")
    else:
        logger.warning("No Friedman feature-group rows emitted under either anchor.")

    # --- RQ4: WP vs CP ---
    if cp_results is not None and not cp_results.empty:
        # Build per-dataset comparison
        metric_col = (
            "auc_pr_mean" if "auc_pr_mean" in wp_results.columns else "auc_pr"
        )
        wp_agg = (
            wp_results.groupby("dataset")[metric_col]
            .median()
            .reset_index()
            .rename(columns={metric_col: "wp_auc_pr"})
        )
        cp_col = "auc_pr"
        cp_agg = (
            cp_results.groupby("test_dataset")[cp_col]
            .median()
            .reset_index()
            .rename(columns={"test_dataset": "dataset", cp_col: "cp_auc_pr"})
        )
        cmp = pd.merge(wp_agg, cp_agg, on="dataset", how="inner")
        if len(cmp) >= 2:
            wt = wilcoxon_test(cmp["wp_auc_pr"].tolist(), cmp["cp_auc_pr"].tolist())
            cd = cliff_delta(cmp["wp_auc_pr"].tolist(), cmp["cp_auc_pr"].tolist())
            cmp["delta"] = cmp["wp_auc_pr"] - cmp["cp_auc_pr"]
            cmp["pct_drop"] = (cmp["delta"] / cmp["wp_auc_pr"] * 100).round(2)
            wp_cp_path = out / "wp_vs_cp_stats.csv"
            cmp.to_csv(wp_cp_path, index=False)
            logger.info("Saved %s", wp_cp_path)

            print("\n===== RQ4: WP vs CP Comparison =====")
            print(cmp.to_string(index=False))
            print(
                f"\nWilcoxon p = {wt['p_value']:.4f}  |  "
                f"Cliff's δ = {cd['delta']:.3f} ({cd['magnitude']})"
            )
        else:
            logger.warning("Too few datasets to compare WP vs CP statistically.")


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
    logger.info("STATISTICAL ANALYSIS  started %s", datetime.now().isoformat())
    logger.info("=" * 60)

    wp_path = RESULTS_DIR / "wp_results_summary.csv"
    cp_path = RESULTS_DIR / "cp_results_raw.csv"

    if not wp_path.exists():
        logger.error("WP results not found at %s. Run experiments_wp.py first.", wp_path)
        sys.exit(1)

    wp = pd.read_csv(wp_path)
    cp = pd.read_csv(cp_path) if cp_path.exists() else None

    generate_stats_report(wp, cp)

    logger.info("=" * 60)
    logger.info("STATISTICAL ANALYSIS  completed %s", datetime.now().isoformat())
    logger.info("=" * 60)
