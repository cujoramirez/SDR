"""
interpretability_multimodel.py — Cross-model interpretability comparison.

Motivation
----------
A reviewer (thesis supervisor) raised a precise objection: two models that
score within a negligible effect size of one another need not assign the same
explanatory weight to the same features. "Performa mirip bukan berarti
interpretability-nya sama." Reporting SHAP for a single model (Random Forest)
therefore under-determines the interpretation.

This module answers that objection directly. It holds the data representation
fixed and varies only the classifier, then measures how much the resulting
feature attributions agree across models.

Design
------
For each Jureczko project (class-level CK schema, STAT group):

1. Build ONE shared representation: clean -> StandardScaler. Every model sees
   the identical feature matrix, so any divergence in attribution is due to the
   model, not preprocessing.
2. Tune each classifier (LR, RF, GBT, NB, SVM) with the study's own parameter
   grids via 3-fold AUC-PR GridSearchCV over a SMOTE+clf pipeline, exactly as in
   the main experiment.
3. Refit the tuned bare classifier on SMOTE-resampled training data and explain
   the original (non-resampled) rows:
     * LR              -> LinearExplainer
     * RF, GBT         -> TreeExplainer (TreeSHAP)
     * NB, SVM         -> KernelExplainer over predict_proba (model-agnostic)
4. Reduce to mean|SHAP| per feature, normalised per project so projects of
   different scale contribute equally.

Agreement between two models is the Spearman rank correlation of their
per-feature importance vectors (averaged over projects) plus the Jaccard
overlap of their top-3 features.

Outputs
-------
results/tables/interpretability_multimodel_importance.csv
results/tables/interpretability_model_agreement.csv
results/figures/shap_multimodel_heatmap.{pdf,png}
results/figures/interpretability_agreement_matrix.{pdf,png}

Run:
    python -m src.interpretability_multimodel
"""

from __future__ import annotations

import logging
import sys
from copy import deepcopy
from datetime import datetime
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.stats import spearmanr
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from imblearn.over_sampling import SMOTE

from src.config import (
    FIGURES_DIR,
    PARAM_GRIDS,
    RANDOM_STATE,
    RESULTS_DIR,
    LOG_FORMAT,
    LOG_DATEFMT,
    LOG_FILE,
)
from src.features import get_feature_groups
from src.models import get_all_pipelines
from src.preprocess import Preprocessor

logger = logging.getLogger(__name__)

MODELS = ["LR", "RF", "GBT", "NB", "SVM"]
ANCHOR_FAMILY = "jureczko"
ANCHOR_GROUP = "STAT"
KERNEL_BG = 15        # k-means background summary size for KernelExplainer
KERNEL_EXPLAIN = 150  # rows explained for the model-agnostic models
TOP_K = 3             # top-feature overlap depth


# ==============================================================================
# Per-model SHAP on a shared representation
# ==============================================================================


def _strip_clf_params(best_params: dict) -> dict:
    """Map ``clf__x`` grid keys to bare-estimator keyword arguments."""
    return {k.split("clf__", 1)[1]: v for k, v in best_params.items() if k.startswith("clf__")}


def _tuned_clf(model_name: str, X: pd.DataFrame, y: pd.Series):
    """Tune the SMOTE+clf pipeline and return a bare clf with the best params."""
    pipe = deepcopy(get_all_pipelines()[model_name])
    grid = PARAM_GRIDS[model_name]
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(pipe, grid, scoring="average_precision", cv=inner,
                          n_jobs=-1, refit=True, error_score=0.0)
    search.fit(X, y)
    clf = deepcopy(search.best_estimator_.named_steps["clf"])
    return clf, _strip_clf_params(search.best_params_)


def mean_abs_shap(model_name: str, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """
    Return mean|SHAP| per feature for ``model_name`` on a shared, scaled X.

    The classifier is tuned, refit on SMOTE-resampled data, and explained on the
    original rows. The explainer is chosen to match the model family.
    """
    clf, _ = _tuned_clf(model_name, X, y)

    # Refit the tuned bare clf on SMOTE-resampled data (the representation the
    # main pipeline learns from), then explain the real, non-resampled rows.
    X_res, y_res = SMOTE(random_state=RANDOM_STATE).fit_resample(X, y)
    clf.fit(X_res, y_res)

    if model_name == "LR":
        explainer = shap.LinearExplainer(clf, X)
        sv = np.asarray(explainer.shap_values(X))
    elif model_name in ("RF", "GBT"):
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
    else:  # NB, SVM — model-agnostic KernelSHAP over predict_proba
        bg = shap.kmeans(X.values, min(KERNEL_BG, len(X)))
        n = min(KERNEL_EXPLAIN, len(X))
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.choice(len(X), size=n, replace=False)
        f = lambda data: clf.predict_proba(data)[:, 1]
        explainer = shap.KernelExplainer(f, bg)
        sv = np.asarray(explainer.shap_values(X.values[idx], nsamples=100, silent=True))
        if sv.ndim == 3:
            sv = sv[:, :, 1]

    return np.abs(sv).mean(axis=0)


# ==============================================================================
# Runner
# ==============================================================================


def run(datasets: dict, output_dir: Path | None = None) -> None:
    fig_dir = Path(output_dir) if output_dir else FIGURES_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    tab_dir = RESULTS_DIR  # config.RESULTS_DIR already points at results/tables
    tab_dir.mkdir(parents=True, exist_ok=True)

    anchor = {n: v for n, v in datasets.items() if v[2].lower() == ANCHOR_FAMILY}
    logger.info("Anchor family %s: %d projects", ANCHOR_FAMILY, len(anchor))

    # per-project, per-model normalised importance over the shared STAT columns
    # records: project -> model -> {feature: norm_importance}
    per_project: dict[str, dict[str, dict[str, float]]] = {}

    for ds_name, (X, y, ds_type, _loc) in sorted(anchor.items()):
        df_tmp = X.copy()
        df_tmp[y.name or "target"] = y
        groups = get_feature_groups(df_tmp, ds_type, y.name or "target")
        cols = groups.get(ANCHOR_GROUP)
        if not cols:
            logger.warning("No %s group for %s — skipping.", ANCHOR_GROUP, ds_name)
            continue

        X_sub = X[cols].copy()
        X_pp = Preprocessor().fit_transform(X_sub)
        # shared scaled representation for every model
        mu, sd = X_pp.mean(), X_pp.std(ddof=0).replace(0, 1.0)
        X_scaled = (X_pp - mu) / sd

        per_project[ds_name] = {}
        for m in MODELS:
            try:
                imp = mean_abs_shap(m, X_scaled, y)
                s = imp.sum()
                norm = imp / s if s > 0 else imp
                per_project[ds_name][m] = dict(zip(cols, norm))
                logger.info("  %s | %s done", ds_name, m)
            except Exception as exc:  # noqa: BLE001
                logger.error("  %s | %s failed: %s", ds_name, m, exc)

    if not per_project:
        logger.error("No interpretability results produced.")
        return

    # ----- aggregate global importance per model (mean over projects) ---------
    all_feats: list[str] = []
    for d in per_project.values():
        for md in d.values():
            for f in md:
                if f not in all_feats:
                    all_feats.append(f)

    imp_rows = []
    global_vec: dict[str, pd.Series] = {}
    for m in MODELS:
        acc = pd.DataFrame(
            [per_project[p][m] for p in per_project if m in per_project[p]]
        ).reindex(columns=all_feats)
        if acc.empty:
            continue
        mean_imp = acc.mean(axis=0).fillna(0.0)
        global_vec[m] = mean_imp
        ranked = mean_imp.sort_values(ascending=False)
        for rank, (feat, val) in enumerate(ranked.items(), start=1):
            imp_rows.append({"model": m, "feature": feat,
                             "mean_abs_shap_norm": round(float(val), 5), "rank": rank})
    imp_df = pd.DataFrame(imp_rows)
    imp_df.to_csv(tab_dir / "interpretability_multimodel_importance.csv", index=False)
    logger.info("Wrote interpretability_multimodel_importance.csv")

    # ----- pairwise agreement -------------------------------------------------
    # per-project Spearman, then averaged (more robust than a single pooled vec)
    agree_rows = []
    present = [m for m in MODELS if m in global_vec]
    for a, b in combinations(present, 2):
        rhos = []
        for p in per_project:
            if a in per_project[p] and b in per_project[p]:
                va = pd.Series(per_project[p][a]).reindex(all_feats).fillna(0.0)
                vb = pd.Series(per_project[p][b]).reindex(all_feats).fillna(0.0)
                rho, _ = spearmanr(va.values, vb.values)
                if not np.isnan(rho):
                    rhos.append(rho)
        top_a = set(global_vec[a].sort_values(ascending=False).head(TOP_K).index)
        top_b = set(global_vec[b].sort_values(ascending=False).head(TOP_K).index)
        jac = len(top_a & top_b) / len(top_a | top_b) if (top_a | top_b) else np.nan
        agree_rows.append({
            "model_a": a, "model_b": b,
            "spearman_mean": round(float(np.mean(rhos)), 3) if rhos else np.nan,
            "spearman_std": round(float(np.std(rhos)), 3) if rhos else np.nan,
            f"top{TOP_K}_jaccard": round(float(jac), 3),
            "top_a": ",".join(list(top_a)),
            "top_b": ",".join(list(top_b)),
        })
    agree_df = pd.DataFrame(agree_rows)
    agree_df.to_csv(tab_dir / "interpretability_model_agreement.csv", index=False)
    logger.info("Wrote interpretability_model_agreement.csv")

    # ----- figure 1: feature x model importance heatmap -----------------------
    avg_overall = pd.DataFrame(global_vec).mean(axis=1).sort_values(ascending=False)
    top_feats = avg_overall.head(10).index.tolist()
    heat = pd.DataFrame({m: global_vec[m] for m in present}).reindex(top_feats)
    fig, ax = plt.subplots(figsize=(1.3 * len(present) + 3, 0.55 * len(top_feats) + 2))
    sns.heatmap(heat, annot=True, fmt=".2f", cmap="YlOrRd", linewidths=0.5,
                cbar_kws={"label": "normalised mean |SHAP|"}, ax=ax)
    ax.set_title("Per-model feature attribution (Jureczko, STAT)", fontsize=12)
    ax.set_xlabel("Model"); ax.set_ylabel("Feature")
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_multimodel_heatmap.png", dpi=150, bbox_inches="tight")
    plt.savefig(fig_dir / "shap_multimodel_heatmap.pdf", bbox_inches="tight")
    plt.close("all")

    # ----- figure 2: model x model agreement matrix ---------------------------
    M = pd.DataFrame(np.eye(len(present)), index=present, columns=present)
    for r in agree_rows:
        M.loc[r["model_a"], r["model_b"]] = r["spearman_mean"]
        M.loc[r["model_b"], r["model_a"]] = r["spearman_mean"]
    fig, ax = plt.subplots(figsize=(0.9 * len(present) + 2.5, 0.9 * len(present) + 2))
    sns.heatmap(M.astype(float), annot=True, fmt=".2f", cmap="RdYlGn", center=0,
                vmin=-1, vmax=1, linewidths=0.5,
                cbar_kws={"label": "Spearman ρ (feature importances)"}, ax=ax)
    ax.set_title("Cross-model interpretation agreement\n(Jureczko, STAT)", fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "interpretability_agreement_matrix.png", dpi=150, bbox_inches="tight")
    plt.savefig(fig_dir / "interpretability_agreement_matrix.pdf", bbox_inches="tight")
    plt.close("all")

    # ----- console summary ----------------------------------------------------
    logger.info("\n===== TOP-3 FEATURES PER MODEL =====")
    for m in present:
        top = global_vec[m].sort_values(ascending=False).head(3)
        logger.info("  %-4s: %s", m, ", ".join(f"{f}({v:.2f})" for f, v in top.items()))
    logger.info("\n===== PAIRWISE AGREEMENT =====")
    logger.info("\n%s", agree_df.to_string(index=False))
    if not agree_df["spearman_mean"].isna().all():
        logger.info("Mean pairwise Spearman: %.3f (min %.3f, max %.3f)",
                    agree_df["spearman_mean"].mean(),
                    agree_df["spearman_mean"].min(),
                    agree_df["spearman_mean"].max())


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format=LOG_FORMAT, datefmt=LOG_DATEFMT,
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(str(LOG_FILE), mode="a", encoding="utf-8")],
    )
    logger.info("=" * 60)
    logger.info("MULTI-MODEL INTERPRETABILITY started %s", datetime.now().isoformat())
    logger.info("=" * 60)

    from src.experiments_wp import _load_all_datasets
    ds = _load_all_datasets()
    if not ds:
        logger.error("No datasets. Run download_data.py first.")
        sys.exit(1)
    run(ds)
    logger.info("DONE %s", datetime.now().isoformat())
