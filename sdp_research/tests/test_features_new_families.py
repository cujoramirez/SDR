"""Tests for the feature-group routing of the three new dataset families."""

import pandas as pd
import pytest

from src.features import get_feature_groups


def _synthetic_jit_df() -> pd.DataFrame:
    """JIT-shaped df with 14 Kamei metrics and a contains_bug target."""
    cols = [
        "NS", "NM", "ND", "LA", "LD", "LT", "AGE",
        "NUC", "EXP", "REXP", "SEXP", "NDEV", "FIX", "ENT",
        "contains_bug",
    ]
    return pd.DataFrame({c: [0.0, 1.0, 2.0] for c in cols})


def _synthetic_mj12a_df() -> pd.DataFrame:
    """MJ12A-shaped df with CK metrics, process metrics, and a bug target."""
    cols = [
        # CK metrics (STAT group)
        "wmc", "dit", "noc", "cbo", "rfc", "lcom",
        # SIZE proxies (SIZE group)
        "loc", "npm", "amc",
        # Process metrics (PROC group)
        "numberOfRevisions", "numberOfBugFixes", "numberOfAuthors",
        "codeChurn",
        "bug",
    ]
    return pd.DataFrame({c: [0.0, 1.0, 2.0] for c in cols})


def _synthetic_bughunter_df() -> pd.DataFrame:
    """BugHunter-shaped df with CK / size metrics and a buggy target."""
    cols = [
        "wmc", "dit", "noc", "cbo", "rfc", "lcom",
        "loc", "npm",
        "buggy",
    ]
    return pd.DataFrame({c: [0.0, 1.0, 2.0] for c in cols})


def test_jit_feature_group_orthogonal():
    df = _synthetic_jit_df()
    groups = get_feature_groups(df, dataset_type="jit", target_col="contains_bug")
    # JIT and ALL should be populated; SIZE/STAT/PROC must be None.
    assert groups["JIT"] is not None
    assert len(groups["JIT"]) == 14
    assert groups["ALL"] is not None
    assert len(groups["ALL"]) == 14
    assert groups["SIZE"] is None
    assert groups["STAT"] is None
    assert groups["PROC"] is None


def test_mj12a_all_three_groups_available():
    df = _synthetic_mj12a_df()
    groups = get_feature_groups(df, dataset_type="mj12a", target_col="bug")
    # SIZE/STAT/PROC/ALL all populated; JIT must be None.
    assert groups["SIZE"] is not None and len(groups["SIZE"]) >= 2
    assert groups["STAT"] is not None and len(groups["STAT"]) >= 2
    assert groups["PROC"] is not None and len(groups["PROC"]) >= 2
    assert groups["ALL"] is not None
    assert groups.get("JIT") is None


def test_bughunter_size_stat_groups_available():
    df = _synthetic_bughunter_df()
    groups = get_feature_groups(df, dataset_type="bughunter", target_col="buggy")
    assert groups["SIZE"] is not None and len(groups["SIZE"]) >= 2
    assert groups["STAT"] is not None and len(groups["STAT"]) >= 2
    # PROC unavailable on bughunter (no process metrics in synthetic df)
    assert groups["PROC"] is None
    assert groups.get("JIT") is None
