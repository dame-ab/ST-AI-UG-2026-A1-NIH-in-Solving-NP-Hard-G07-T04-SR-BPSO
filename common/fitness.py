"""Wrapper fitness F(s) of paper Eqs. (3)-(4), shared by SR-BPSO and every metaheuristic baseline.

    F(s) = alpha * E_CV(s) + (1 - alpha) * ||s||_0 / N

E_CV is the inner stratified K_in-fold misclassification rate of a 3-NN classifier trained on the
genes with s_j = 1. The inner folds are fixed once per outer fold, so F is deterministic in s.
Each inner fold is z-scored with the statistics of its own training part; these statistics are
pre-computed for all N genes once, and only the selected columns are used per call.

An empty mask cannot be classified; it receives E_CV = 1 (the worst error). SR-BPSO never
evaluates one (the repair operator forbids it), but penalty-only baselines may.
"""
from __future__ import annotations

import numpy as np

from .knn import _knn_core, zscore_stats


class WrapperFitness:
    """Callable fitness F(s) for one outer fold.

    Args:
        X_tr: outer-training expression matrix (n_tr x N); the outer test fold is never seen here.
        y_tr: outer-training labels.
        inner_folds: ``(train_idx, val_idx)`` pairs relative to ``X_tr``.
        n_classes: number of classes C.
        alpha: weight of the error term in Eq. (3) (0.99 in Table 3).
        k: neighbours of the 3-NN wrapper.
        cache: memoise F by mask, so re-visited masks are not re-classified.

    Attributes:
        N: number of genes.
        n_evals: number of calls so far; every call counts against the evaluation budget.
    """

    def __init__(self, X_tr: np.ndarray, y_tr: np.ndarray, inner_folds, n_classes: int,
                 alpha: float = 0.99, k: int = 3, cache: bool = True):
        self.N = X_tr.shape[1]
        self.alpha = float(alpha)
        self.k = int(k)
        self.n_classes = int(n_classes)
        self.n_evals = 0            # every call counts against the budget, cached or not
        self._cache: dict[bytes, tuple[float, float]] | None = {} if cache else None
        self._folds = []
        for tr, va in inner_folds:
            mu, sd = zscore_stats(X_tr[tr])
            self._folds.append(((X_tr[tr] - mu) / sd, y_tr[tr], (X_tr[va] - mu) / sd, y_tr[va]))

    def error(self, mask: np.ndarray) -> float:
        """Inner cross-validated misclassification rate E_CV(s), Eq. (4)."""
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return 1.0
        errs = []
        for A, ya, B, yb in self._folds:
            pred = _knn_core(A[:, idx], ya, B[:, idx], self.n_classes, self.k)
            errs.append(np.mean(pred != yb))
        return float(np.mean(errs))

    def evaluate(self, mask: np.ndarray) -> tuple[float, float]:
        """Return (F, E_CV) for a binary mask of length N."""
        self.n_evals += 1
        mask = np.asarray(mask, dtype=bool)
        key = None
        if self._cache is not None:
            key = np.packbits(mask).tobytes()   # compact, hashable form of the mask
            hit = self._cache.get(key)
            if hit is not None:
                return hit
        e = self.error(mask)
        f = self.alpha * e + (1.0 - self.alpha) * mask.sum() / self.N
        out = (float(f), e)
        if key is not None:
            self._cache[key] = out
        return out

    def __call__(self, mask: np.ndarray) -> float:
        """Return F only; shorthand for ``evaluate(mask)[0]``."""
        return self.evaluate(mask)[0]
