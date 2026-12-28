"""From-scratch k-nearest-neighbour classifier used as the wrapper (paper Section 3.1).

* each selected gene is z-scored with the mean / std of the training part (std 0 -> 1);
* distances are Euclidean;
* a vote tie is broken in favour of the smallest class label;
* a distance tie between training samples is broken by the smaller training index (stable sort).
"""
from __future__ import annotations

import numpy as np


def zscore_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column means and population standard deviations of ``X``.

    A constant column gets std 1 instead of 0, so z-scoring it gives 0 rather than NaN.
    """
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    return mu, sd


def knn_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_classes: int, k: int = 3,
                standardize: bool = True) -> np.ndarray:
    """Predict labels of ``X_te``. ``X_tr`` / ``X_te`` already restricted to the selected genes."""
    if standardize:
        mu, sd = zscore_stats(X_tr)
        X_tr = (X_tr - mu) / sd
        X_te = (X_te - mu) / sd
    return _knn_core(X_tr, y_tr, X_te, n_classes, k)


def knn_votes(A: np.ndarray, y_tr: np.ndarray, B: np.ndarray, n_classes: int, k: int) -> tuple[np.ndarray, int]:
    """Votes per class of the ``k`` nearest rows of ``A`` for every row of ``B``, and the k used.

    ``A`` and ``B`` must already be standardised. ``k`` is capped at the number of training rows.
    """
    # squared Euclidean distances, (n_te, n_tr); exact enough for ranking and clipped at 0
    d2 = (B * B).sum(1)[:, None] + (A * A).sum(1)[None, :] - 2.0 * B @ A.T
    np.maximum(d2, 0.0, out=d2)
    k = min(k, A.shape[0])
    nn = np.argsort(d2, axis=1, kind="stable")[:, :k]
    votes = np.zeros((B.shape[0], n_classes), dtype=np.int64)
    np.add.at(votes, (np.repeat(np.arange(B.shape[0]), k), y_tr[nn].ravel()), 1)
    return votes, k


def _knn_core(A: np.ndarray, y_tr: np.ndarray, B: np.ndarray, n_classes: int, k: int) -> np.ndarray:
    """Majority vote of the ``k`` nearest rows of ``A`` for every row of ``B`` (see ``knn_votes``)."""
    votes, _ = knn_votes(A, y_tr, B, n_classes, k)
    return votes.argmax(axis=1)  # argmax returns the first maximum -> smallest label on ties


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Fraction of correctly predicted labels."""
    return float(np.mean(y_true == y_pred))
