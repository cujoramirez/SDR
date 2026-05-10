"""
models_tabpfn.py — TabPFN v2 foundation-model baseline (MPS-accelerated).

TabPFN v2 (Hollmann et al., NeurIPS 2024) is a transformer pre-trained
on millions of synthetic tabular tasks; it makes zero-shot predictions
without per-dataset gradient training and routinely matches or beats
gradient-boosted trees on small (≤ 10 k row) imbalanced data.

This module is **opt-in**:

    pip install "tabpfn>=2.0,<3"            # ~3 GB of weights download
    SDP_ENABLE_TABPFN=1 python -m src.experiments_wp

The runtime cost is one ~3 GB checkpoint download on first use; after
that, predictions for an SDP-scale fold complete in 2–6 s on an
Apple-Silicon GPU.

Author: SDP Research Pipeline
"""
from __future__ import annotations

import os

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE


def _tabpfn_device() -> str:
    """Pick the best available device string for TabPFNClassifier."""
    try:
        import torch
        if os.environ.get("SDP_FORCE_CPU_TABPFN", "0") == "1":
            return "cpu"
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:  # noqa: BLE001 — torch optional
        pass
    return "cpu"


def build_tabpfn_pipeline() -> Pipeline:
    """
    Build a leakage-safe pipeline:  scaler → SMOTE → TabPFNClassifier.

    Notes
    -----
    * TabPFN expects features standardised to zero mean / unit variance,
      so a ``StandardScaler`` is mandatory.
    * SMOTE is applied inside the pipeline to handle SDP class
      imbalance; TabPFN itself has no built-in re-balancing.
    * The ``random_state`` is forwarded to TabPFN for ensemble seed
      stability.

    Returns
    -------
    imblearn.pipeline.Pipeline
    """
    # Lazy import so the project boots cleanly when TabPFN is not
    # installed (the default).
    from tabpfn import TabPFNClassifier

    device = _tabpfn_device()
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "clf",
                TabPFNClassifier(
                    device=device,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
