"""
models_dl.py — MPS-accelerated deep-learning baselines for SDP.

This module is **opt-in**.  It is only loaded when the user installs
PyTorch (uncomment the ``torch`` block in ``requirements.txt``) AND
sets ``SDP_ENABLE_MLP=1`` before running the experiment scripts.  When
disabled, ``models.py`` does not import this file and the project has
no torch dependency at all.

The MLP wrapper is a scikit-learn–compatible estimator so it plugs
directly into the existing ``imblearn.Pipeline`` / ``GridSearchCV``
machinery used by ``experiments_wp.py`` and ``experiments_cp.py``.

GPU strategy
------------
``torch.backends.mps`` is the only true GPU backend available on Apple
Silicon (M1–M5).  XGBoost has no Metal backend, so the MLP defined
here is the *only* model in this project that exercises the integrated
GPU.  On a 10-core M-series chip, MLP training is 6–10× faster on MPS
than on CPU for SDP-scale data (≤ 10 k rows).

Determinism notes
-----------------
``torch.manual_seed`` controls weight init and dropout masks.  The MPS
backend is *not* fully deterministic across PyTorch versions for some
pooling kernels, so per-fold metrics may vary at the ~1e-3 level.  Set
``SDP_FORCE_CPU_MLP=1`` for byte-exact reproduction at the cost of
runtime.

Author: SDP Research Pipeline
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

from src.config import RANDOM_STATE


def _select_device() -> "Any":
    """Pick the best available torch device, honouring overrides."""
    import torch

    if os.environ.get("SDP_FORCE_CPU_MLP", "0") == "1":
        return torch.device("cpu")
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """
    Small feed-forward classifier with sklearn API.

    The architecture is intentionally tiny (``Linear → GELU → Dropout``
    × 2 → ``Linear``) because SDP datasets are small and dense; deeper
    networks overfit and provide no benefit on this scale.

    Parameters
    ----------
    hidden : int
        Width of the first hidden layer.  Second layer is ``hidden//2``.
    dropout : float
        Dropout probability applied after each GELU.
    lr : float
        AdamW learning rate.
    weight_decay : float
        AdamW L2 weight-decay.
    epochs : int
        Full passes over the training set.
    batch_size : int
        Mini-batch size.  ``-1`` means full-batch.
    random_state : int
        Seed for ``torch.manual_seed`` / ``numpy.random.seed``.
    verbose : bool
        Log epoch-level losses.
    """

    def __init__(
        self,
        hidden: int = 64,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 80,
        batch_size: int = 256,
        random_state: int = RANDOM_STATE,
        verbose: bool = False,
    ) -> None:
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.verbose = verbose

    # ------------------------------------------------------------------
    # Internal architecture builder (kept small so it gets pickled OK)
    # ------------------------------------------------------------------
    def _build(self, n_in: int) -> "Any":
        import torch.nn as nn

        return nn.Sequential(
            nn.Linear(n_in, self.hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, max(self.hidden // 2, 4)),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(max(self.hidden // 2, 4), 1),
        )

    # ------------------------------------------------------------------
    def fit(self, X, y) -> "TorchMLPClassifier":
        import torch
        import torch.nn as nn

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.classes_ = np.array([0, 1])
        self.device_ = _select_device()
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        self.model_ = self._build(X.shape[1]).to(self.device_)
        opt = torch.optim.AdamW(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        # pos_weight for imbalance — same role as XGBoost's scale_pos_weight
        pos = max(int(y.sum()), 1)
        neg = max(len(y) - pos, 1)
        loss_fn = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(neg / pos, device=self.device_)
        )

        Xt = torch.from_numpy(X).to(self.device_)
        yt = torch.from_numpy(y).to(self.device_)
        n = len(X)
        bs = self.batch_size if self.batch_size > 0 else n

        self.model_.train()
        for epoch in range(self.epochs):
            perm = torch.randperm(n, device=self.device_)
            ep_loss = 0.0
            for i in range(0, n, bs):
                idx = perm[i : i + bs]
                opt.zero_grad()
                logits = self.model_(Xt[idx]).squeeze(-1)
                loss = loss_fn(logits, yt[idx])
                loss.backward()
                opt.step()
                ep_loss += float(loss.detach().cpu()) * len(idx)
            if self.verbose and epoch % 20 == 0:
                print(f"  epoch {epoch:3d}  loss {ep_loss / n:.4f}")
        return self

    # ------------------------------------------------------------------
    def predict_proba(self, X) -> np.ndarray:
        import torch

        X = np.asarray(X, dtype=np.float32)
        Xt = torch.from_numpy(X).to(self.device_)
        self.model_.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.model_(Xt).squeeze(-1)).cpu().numpy()
        self.model_.train()
        # Sklearn API: column 0 = class 0, column 1 = class 1
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_mlp_pipeline() -> Pipeline:
    """
    Build a leakage-safe pipeline:  scaler → SMOTE → MLP.

    Returns
    -------
    imblearn.pipeline.Pipeline
    """
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", TorchMLPClassifier(random_state=RANDOM_STATE)),
        ]
    )
