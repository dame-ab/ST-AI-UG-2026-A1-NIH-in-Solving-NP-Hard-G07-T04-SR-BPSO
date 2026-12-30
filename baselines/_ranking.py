"""Panel-size choice shared by the three ranking selectors of Study 3b (PREREGISTRATION_v3.md, Section 9).

The panel size K in {5, 10, ..., K_max} (K_max = 50) is chosen by the mean inner-fold balanced
accuracy of the 3-NN; ties go to the smaller K. The ranking is recomputed on every inner training
part, so neither the inner validation part nor the outer test fold can influence a ranking. The
final panel is the first K genes of the ranking of the whole outer-training part. This is the loop
of baselines/mrmr.py with the ranking passed in as a function and the means compared at 12 decimals. With fewer than K genes the panel
is simply all genes, as there.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from analysis.metrics import balanced_accuracy
from common.knn import knn_predict, zscore_stats

Ranking = Callable[[np.ndarray, np.ndarray], np.ndarray]


def zscore(X: np.ndarray) -> np.ndarray:
    """Genes z-scored on ``X``. A constant gene becomes exactly 0: rounding can give it a standard
    deviation near 1e-15 instead of 0, which would turn it into a column of +1 or -1."""
    mu, sd = zscore_stats(X)
    Z = (X - mu) / sd
    Z[:, X.max(axis=0) == X.min(axis=0)] = 0.0
    return Z


def best_first(*scores: np.ndarray) -> np.ndarray:
    """Gene indices by decreasing score; later scores break ties, then the smaller gene index."""
    return np.lexsort([-np.asarray(s) for s in reversed(scores)])      # lexsort is stable


def run_ranking_fold(rank: Ranking, X_tr, y_tr, X_te, y_te, inner_folds, n_classes: int, cfg: dict) -> dict:
    """One outer fold of a ranking selector.

    Args:
        rank: ``rank(X, y)`` gives all gene indices, best first, from the training part it receives.
        X_tr, y_tr: outer-training part. X_te, y_te: outer test fold, used once at the end.
        inner_folds: list of (train_idx, val_idx) relative to ``X_tr``.
        n_classes, cfg: as for every selector.
    """
    k = cfg["fitness"]["knn_k"]
    K_max = cfg["srbpso"]["K_max"]
    grid = list(range(5, K_max + 1, 5)) or [K_max]
    inner_bacc = np.zeros((len(inner_folds), len(grid)))
    for a, (tr, va) in enumerate(inner_folds):
        order = rank(X_tr[tr], y_tr[tr])
        for b, K in enumerate(grid):
            g = order[:K]
            pred = knn_predict(X_tr[tr][:, g], y_tr[tr], X_tr[va][:, g], n_classes, k)
            inner_bacc[a, b] = balanced_accuracy(y_tr[va], pred, n_classes)
    cv = inner_bacc.mean(axis=0)
    rounded = np.round(cv, 12)                                     # means equal on paper are ties
    best = int(np.flatnonzero(rounded == rounded.max())[0])        # tie -> smaller K
    genes = rank(X_tr, y_tr)[:grid[best]]
    pred = knn_predict(X_tr[:, genes], y_tr, X_te[:, genes], n_classes, k)
    return {
        "test_acc": float(np.mean(pred == y_te)),
        "test_bacc": balanced_accuracy(y_te, pred, n_classes),
        "n_selected": int(genes.size),
        "selected": sorted(int(g) for g in genes),
        "K_grid": grid,
        "inner_cv_bacc": cv.tolist(),
        "y_test": np.asarray(y_te).tolist(),
        "y_pred": pred.tolist(),
    }
