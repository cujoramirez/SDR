"""
features.py — Feature group definitions and column matching.

Maps the abstract metric groups (SIZE, STAT, PROC, ALL) to the
concrete column names that actually exist in each dataset.  This
is necessary because naming conventions differ between the Jureczko
and AEEEM collections.

Author: SDP Research Pipeline
"""

from __future__ import annotations

import logging
from typing import Optional

import pandas as pd

from src.config import SIZE_FEATURES, STAT_FEATURES, PROC_FEATURES, JIT_FEATURES

logger = logging.getLogger(__name__)


def _match_columns(
    candidates: list[str],
    actual_columns: list[str],
) -> list[str]:
    """
    Return the subset of *candidates* that appear in *actual_columns*
    using case-insensitive matching.

    Parameters
    ----------
    candidates : list[str]
        Feature names defined in ``config.py``.
    actual_columns : list[str]
        Columns present in the DataFrame.

    Returns
    -------
    list[str]
        Matched column names (using the casing from *actual_columns*).
    """
    actual_lower = {c.lower(): c for c in actual_columns}
    matched = []
    seen_lower: set[str] = set()
    for cand in candidates:
        key = cand.lower()
        if key in actual_lower and key not in seen_lower:
            matched.append(actual_lower[key])
            seen_lower.add(key)
    return matched


def get_feature_groups(
    df: pd.DataFrame,
    dataset_type: str,
    target_col: str,
) -> dict[str, Optional[list[str]]]:
    """
    Determine which metric groups are available for a given DataFrame.

    Routing
    -------
    * `jureczko`, `nasa`, `bughunter` → SIZE + STAT (no PROC).
    * `aeeem`, `mj12a`                → SIZE + STAT + PROC.
    * `jit`                           → JIT only (orthogonal feature group).

    JIT is ORTHOGONAL: only the `jit` family exposes the JIT group, and
    JIT datasets do not contribute to SIZE/STAT/PROC. This keeps Friedman
    feature-group tests defensible by never mixing commit-level Kamei
    metrics with class-level CK metrics inside the same group.
    """
    feature_cols = [c for c in df.columns if c != target_col]
    ds_type_lower = dataset_type.lower()

    groups: dict[str, Optional[list[str]]] = {}

    if ds_type_lower == "jit":
        jit_cols = _match_columns(JIT_FEATURES, feature_cols)
        groups["SIZE"] = None
        groups["STAT"] = None
        groups["PROC"] = None
        if len(jit_cols) >= 2:
            groups["JIT"] = jit_cols
            groups["ALL"] = list(jit_cols)  # defensive copy: avoid aliasing JIT and ALL
            logger.info("JIT group: %d features matched — %s", len(jit_cols), jit_cols)
        else:
            groups["JIT"] = None
            groups["ALL"] = None
            logger.warning(
                "JIT group: only %d features matched (%s) — disabled.",
                len(jit_cols),
                jit_cols,
            )
        # Log unmatched JIT columns (parity with non-JIT path)
        matched = set(jit_cols) if jit_cols else set()
        unmatched = [c for c in feature_cols if c not in matched]
        if unmatched:
            logger.debug("Unmatched JIT columns (not in JIT_FEATURES): %s", unmatched)
        return groups

    # All non-JIT families: SIZE / STAT / PROC routing
    size_cols = _match_columns(SIZE_FEATURES, feature_cols)
    stat_cols = _match_columns(STAT_FEATURES, feature_cols)
    proc_cols = _match_columns(PROC_FEATURES, feature_cols)

    groups["JIT"] = None  # never populated for non-JIT families

    if len(size_cols) >= 2:
        groups["SIZE"] = size_cols
        logger.info("SIZE group: %d features matched — %s", len(size_cols), size_cols)
    else:
        groups["SIZE"] = None
        logger.warning(
            "SIZE group: only %d features matched (%s) — disabled.",
            len(size_cols),
            size_cols,
        )

    if len(stat_cols) >= 2:
        groups["STAT"] = stat_cols
        logger.info("STAT group: %d features matched — %s", len(stat_cols), stat_cols)
    else:
        groups["STAT"] = None
        logger.warning(
            "STAT group: only %d features matched (%s) — disabled.",
            len(stat_cols),
            stat_cols,
        )

    # PROC is now available on aeeem AND mj12a
    proc_eligible = ds_type_lower in ("aeeem", "mj12a")
    if proc_eligible and len(proc_cols) >= 2:
        groups["PROC"] = proc_cols
        logger.info("PROC group: %d features matched — %s", len(proc_cols), proc_cols)
    else:
        groups["PROC"] = None
        if proc_eligible:
            logger.warning(
                "PROC group: only %d features matched (%s) — disabled.",
                len(proc_cols),
                proc_cols,
            )
        else:
            logger.info("PROC group: skipped (not available for %s datasets).", dataset_type)

    # ALL — union of matched features from all non-None non-JIT groups
    all_cols: list[str] = []
    seen: set[str] = set()
    for g in ("SIZE", "STAT", "PROC"):
        if groups[g] is not None:
            for c in groups[g]:
                if c not in seen:
                    all_cols.append(c)
                    seen.add(c)

    if len(all_cols) >= 2:
        groups["ALL"] = all_cols
        logger.info("ALL group: %d features", len(all_cols))
    else:
        # Fallback: every numeric column except target
        numeric_cols = [
            c
            for c in df.select_dtypes(include=["number"]).columns
            if c != target_col
        ]
        groups["ALL"] = numeric_cols
        logger.warning(
            "ALL group: union too small; falling back to all %d numeric cols.",
            len(numeric_cols),
        )

    all_matched = set(all_cols)
    unmatched = [c for c in feature_cols if c not in all_matched]
    if unmatched:
        logger.debug("Unmatched columns (not in any group): %s", unmatched)

    return groups
