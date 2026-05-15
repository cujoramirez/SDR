"""Tests for the SVM size-gated param-grid resolver."""

import importlib
import os

import pytest


def test_resolver_returns_full_svm_grid_below_threshold():
    from src.config import (
        PARAM_GRIDS,
        SVM_LARGE_DATASET_THRESHOLD,
        resolve_param_grid,
    )

    assert (
        resolve_param_grid("SVM", SVM_LARGE_DATASET_THRESHOLD - 1)
        == PARAM_GRIDS["SVM"]
    )
    assert (
        resolve_param_grid("SVM", SVM_LARGE_DATASET_THRESHOLD)
        == PARAM_GRIDS["SVM"]
    )


def test_resolver_returns_light_svm_grid_above_threshold():
    from src.config import (
        SVM_LARGE_DATASET_THRESHOLD,
        SVM_PARAM_GRID_LIGHT,
        resolve_param_grid,
    )

    assert (
        resolve_param_grid("SVM", SVM_LARGE_DATASET_THRESHOLD + 1)
        == SVM_PARAM_GRID_LIGHT
    )
    assert resolve_param_grid("SVM", 1_000_000) == SVM_PARAM_GRID_LIGHT


def test_resolver_unaffected_for_non_svm_models():
    from src.config import PARAM_GRIDS, resolve_param_grid

    for model in ("LR", "RF", "GBT", "NB"):
        assert resolve_param_grid(model, 1) == PARAM_GRIDS[model]
        assert resolve_param_grid(model, 1_000_000) == PARAM_GRIDS[model]


def test_resolver_threshold_overridable_via_env(monkeypatch):
    import src.config as cfg

    monkeypatch.setenv("SDP_SVM_LARGE_DATASET_THRESHOLD", "100")
    importlib.reload(cfg)
    try:
        assert cfg.SVM_LARGE_DATASET_THRESHOLD == 100
        assert cfg.resolve_param_grid("SVM", 101) == cfg.SVM_PARAM_GRID_LIGHT
        assert cfg.resolve_param_grid("SVM", 99) == cfg.PARAM_GRIDS["SVM"]
    finally:
        monkeypatch.delenv("SDP_SVM_LARGE_DATASET_THRESHOLD", raising=False)
        importlib.reload(cfg)


def test_light_svm_grid_is_singleton():
    """
    The light grid must collapse to a single hyperparameter point so
    GridSearchCV does no real search (3-fold inner CV = 3 fits/outer
    fold instead of 18).
    """
    from src.config import SVM_PARAM_GRID_LIGHT

    n_combinations = 1
    for values in SVM_PARAM_GRID_LIGHT.values():
        n_combinations *= len(values)
    assert n_combinations == 1
