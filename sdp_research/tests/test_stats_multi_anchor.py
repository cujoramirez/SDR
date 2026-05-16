"""Tests for multi-anchor reporting in the Friedman feature-group test."""

import pandas as pd
import pytest

from src.stats import generate_stats_report


def _build_synthetic_wp_summary(tmp_path):
    """
    Synthesize a WP summary where:
    * GBT has the highest MEAN AUC-PR across all rows (bimodal: many 0.5s + high
      outliers push the mean to ~0.695, above RF's 0.63)
    * RF has the highest MEDIAN AUC-PR (tight cluster at 0.63; GBT median ~0.625)
    * Three feature groups (STAT, ALL, CK) — Friedman requires ≥ 3 groups
    """
    rows = []
    datasets = [f"ds{i}" for i in range(10)]
    # GBT: bimodal — 5 datasets at 0.50, 5 at very-high; mean > RF, median < RF
    gbt_aucpr_stat = [0.50, 0.50, 0.50, 0.50, 0.50, 0.75, 0.82, 0.88, 0.94, 0.97]
    gbt_aucpr_all  = [0.50, 0.50, 0.50, 0.50, 0.50, 0.78, 0.84, 0.90, 0.95, 0.98]
    gbt_aucpr_ck   = [0.50, 0.50, 0.50, 0.50, 0.50, 0.80, 0.86, 0.92, 0.96, 0.99]
    # RF: tightly clustered near 0.63; mean=0.63, median=0.63 > GBT median ~0.625
    rf_aucpr_stat  = [0.60, 0.61, 0.62, 0.63, 0.63, 0.63, 0.63, 0.64, 0.65, 0.66]
    rf_aucpr_all   = [0.61, 0.62, 0.63, 0.64, 0.64, 0.64, 0.64, 0.65, 0.66, 0.67]
    rf_aucpr_ck    = [0.59, 0.60, 0.61, 0.62, 0.62, 0.62, 0.62, 0.63, 0.64, 0.65]

    for i, ds in enumerate(datasets):
        rows.append({"dataset": ds, "feature_group": "STAT", "model": "GBT",
                     "auc_pr_mean": gbt_aucpr_stat[i]})
        rows.append({"dataset": ds, "feature_group": "ALL",  "model": "GBT",
                     "auc_pr_mean": gbt_aucpr_all[i]})
        rows.append({"dataset": ds, "feature_group": "CK",   "model": "GBT",
                     "auc_pr_mean": gbt_aucpr_ck[i]})
        rows.append({"dataset": ds, "feature_group": "STAT", "model": "RF",
                     "auc_pr_mean": rf_aucpr_stat[i]})
        rows.append({"dataset": ds, "feature_group": "ALL",  "model": "RF",
                     "auc_pr_mean": rf_aucpr_all[i]})
        rows.append({"dataset": ds, "feature_group": "CK",   "model": "RF",
                     "auc_pr_mean": rf_aucpr_ck[i]})
    return pd.DataFrame(rows)


def test_friedman_feature_ranks_csv_has_two_anchors(tmp_path):
    wp = _build_synthetic_wp_summary(tmp_path)
    generate_stats_report(wp, cp_results=None, output_dir=str(tmp_path))

    out = tmp_path / "friedman_feature_ranks.csv"
    assert out.exists(), "friedman_feature_ranks.csv was not written"

    df = pd.read_csv(out)
    assert "anchor_model" in df.columns, \
        f"Expected anchor_model column; got {list(df.columns)}"
    anchors = set(df["anchor_model"].dropna().unique())
    assert anchors == {"GBT", "RF"}, \
        f"Expected anchors {{GBT, RF}}, got {anchors}"


def test_anchors_select_by_mean_and_median(tmp_path):
    """The two anchors are the top model by mean and top by median, distinct."""
    wp = _build_synthetic_wp_summary(tmp_path)
    generate_stats_report(wp, cp_results=None, output_dir=str(tmp_path))
    df = pd.read_csv(tmp_path / "friedman_feature_ranks.csv")
    assert "GBT" in df["anchor_model"].values
    assert "RF" in df["anchor_model"].values


def _build_jit_orthogonal_wp_summary():
    """
    Six families with the actual feature-group layout:
      * Jureczko / NASA / BugHunter / MJ12A datasets have SIZE+STAT+ALL
      * AEEEM has PROC+ALL only
      * JIT family has JIT+ALL only
    Before the fix, the Friedman feature-group pivot would dropna all rows
    because no single dataset has both JIT and SIZE columns populated.
    """
    rows: list[dict] = []
    families: list[tuple[str, list[str], list[str]]] = [
        ("ds_j{}", ["SIZE", "STAT", "ALL"], ["LR", "RF", "GBT", "NB", "SVM"]),
        ("ds_n{}", ["SIZE", "STAT", "ALL"], ["LR", "RF", "GBT", "NB", "SVM"]),
        ("ds_bh{}", ["SIZE", "STAT", "ALL"], ["LR", "RF", "GBT", "NB", "SVM"]),
        ("ds_mj{}", ["SIZE", "STAT", "ALL"], ["LR", "RF", "GBT", "NB", "SVM"]),
        ("ds_ae{}", ["PROC", "ALL"], ["LR", "RF", "GBT", "NB", "SVM"]),
        ("ds_jit{}", ["JIT", "ALL"], ["LR", "RF", "GBT", "NB", "SVM"]),
    ]
    auc_by_model = {"LR": 0.55, "RF": 0.65, "GBT": 0.63, "NB": 0.50, "SVM": 0.58}
    for tpl, groups, models in families:
        for i in range(4):
            ds = tpl.format(i)
            for grp in groups:
                for mdl in models:
                    rows.append({
                        "dataset": ds, "feature_group": grp, "model": mdl,
                        "auc_pr_mean": auc_by_model[mdl] + 0.01 * i,
                    })
    return pd.DataFrame(rows)


def test_friedman_feature_groups_survives_jit_orthogonal_layout(tmp_path):
    """
    Regression for the bug observed after T12: with JIT included in the
    pivot columns alongside SIZE/STAT/ALL, .dropna() emptied the table
    because no dataset has all four. The fix excludes JIT (like PROC).
    """
    wp = _build_jit_orthogonal_wp_summary()
    generate_stats_report(wp, cp_results=None, output_dir=str(tmp_path))

    out = tmp_path / "friedman_feature_ranks.csv"
    assert out.exists(), "friedman_feature_ranks.csv was not written"
    df = pd.read_csv(out)
    assert not df.empty, "Friedman feature-group output is empty"
    groups = set(df["feature_group"].unique())
    assert groups == {"SIZE", "STAT", "ALL"}, (
        f"Expected SIZE/STAT/ALL only (PROC+JIT excluded); got {groups}"
    )
    anchors = set(df["anchor_model"].dropna().unique())
    assert anchors, "No anchor_model values recorded"
