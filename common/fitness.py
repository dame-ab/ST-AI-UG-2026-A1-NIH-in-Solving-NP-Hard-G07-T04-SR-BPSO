"""Wrapper fitness F(s) of paper Eqs. (3)-(4), shared by SR-BPSO and every metaheuristic baseline.

    F(s) = alpha * E_CV(s) + (1 - alpha) * ||s||_0 / N

E_CV is the inner stratified K_in-fold misclassification rate of a 3-NN classifier trained on the
genes with s_j = 1. The inner folds are fixed once per outer fold, so F is deterministic in s.
Each inner fold is z-scored with the statistics of its own training part; these statistics are
pre-computed for all N genes once, and only the selected columns are used per call.

Phase 2 (campaign v2, ``balanced=True``): E_CV is the inner *balanced* error rate, 1 minus the
mean per-class recall on each inner validation fold, averaged over the folds. Every class then
counts equally, which matters on imbalanced data (lung: imbalance ratio 23.2). v1 used the plain
error rate (``balanced=False``, the default).

Campaign v3 (PREREGISTRATION_v3.md, Sections 1 and 8), all off by default:
    loss="brier"         E_CV is the balanced Brier score of the 3-NN vote fractions, see ``brier_loss``
    size_norm="K_max"    the size term is ||s||_0 / K_max instead of ||s||_0 / N
    budget_penalty=beta  F gets the extra term beta * max(0, ||s||_0 - K_max) / K_max (soft-penalty arm)

An empty mask cannot be classified; it receives E_CV = 1 (the worst error). SR-BPSO never
evaluates one (the repair operator forbids it), but penalty-only baselines may.
"""
from __future__ import annotations

import copy

import numpy as np

from .knn import _knn_core, knn_votes, zscore_stats


def _balanced_error(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    """1 - mean recall over the classes present in ``y``."""
    total = np.bincount(y, minlength=n_classes)
    correct = np.bincount(y[pred == y], minlength=n_classes)
    present = total > 0
    return float(1.0 - np.mean(correct[present] / total[present]))


def brier_loss(y: np.ndarray, votes: np.ndarray, k: int) -> float:
    """Balanced Brier score of vote fractions, in [0, 1].

    Mean over the classes present in ``y`` of the mean over their samples i of
    1/2 * sum_c (votes_ic / k - 1[y_i = c])^2.
    """
    d = votes / k
    d[np.arange(y.size), y] -= 1.0
    per_sample = 0.5 * (d * d).sum(axis=1)
    total = np.bincount(y, minlength=votes.shape[1])
    summed = np.bincount(y, weights=per_sample, minlength=votes.shape[1])
    present = total > 0
    return float(np.mean(summed[present] / total[present]))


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
        balanced: use the balanced error rate (campaign v2) instead of the plain error rate.
        loss: "error", "balanced_error" or "brier"; ``None`` follows ``balanced``.
        size_norm: "N" or "K_max", the divisor of the size term.
        K_max: gene budget; needed by size_norm="K_max" and by ``budget_penalty``.
        budget_penalty: weight beta of the soft penalty above K_max (0 = no penalty).
        n_first: number of folds in repeat 1 of a repeated split; ``None`` means all folds.

    Attributes:
        N: number of genes.
        n_evals: number of calls so far; every call counts against the evaluation budget.
    """

    def __init__(self, X_tr: np.ndarray, y_tr: np.ndarray, inner_folds, n_classes: int,
                 alpha: float = 0.99, k: int = 3, cache: bool = True, balanced: bool = False,
                 loss: str | None = None, size_norm: str = "N", K_max: int | None = None,
                 budget_penalty: float = 0.0, n_first: int | None = None):
        self.loss = loss or ("balanced_error" if balanced else "error")
        if self.loss not in ("error", "balanced_error", "brier"):
            raise ValueError(f"unknown loss {loss!r}")
        if size_norm not in ("N", "K_max"):
            raise ValueError(f"unknown size_norm {size_norm!r}")
        if K_max is None and (size_norm == "K_max" or budget_penalty):
            raise ValueError("size_norm='K_max' and budget_penalty need K_max")
        self.N = X_tr.shape[1]
        self.size_ref = self.N if size_norm == "N" else int(K_max)
        self.K_max = K_max
        self.budget_penalty = float(budget_penalty)
        self.alpha = float(alpha)
        self.k = int(k)
        self.n_classes = int(n_classes)
        self.n_evals = 0            # every call counts against the budget, cached or not
        self._cache: dict[bytes, tuple[float, float]] | None = {} if cache else None
        self._folds = []
        for tr, va in inner_folds:
            mu, sd = zscore_stats(X_tr[tr])
            self._folds.append(((X_tr[tr] - mu) / sd, y_tr[tr], (X_tr[va] - mu) / sd, y_tr[va]))
        self.n_first = len(self._folds) if n_first is None else int(n_first)

    def single_fold(self, j: int) -> "WrapperFitness":
        """The same objective scored on inner fold ``j`` only, with its own cache and counter."""
        sub = copy.copy(self)
        sub._folds, sub.n_first, sub.n_evals = [self._folds[j]], 1, 0
        sub._cache = None if self._cache is None else {}
        return sub

    def _fold_loss(self, fold, idx: np.ndarray, loss: str) -> float:
        A, ya, B, yb = fold
        if loss == "brier":
            return brier_loss(yb, *knn_votes(A[:, idx], ya, B[:, idx], self.n_classes, self.k))
        pred = _knn_core(A[:, idx], ya, B[:, idx], self.n_classes, self.k)
        return _balanced_error(yb, pred, self.n_classes) if loss == "balanced_error" else np.mean(pred != yb)

    def fold_errors(self, mask: np.ndarray) -> np.ndarray:
        """Balanced 3-NN error on every inner fold of repeat 1; not counted as an evaluation."""
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return np.ones(self.n_first)
        return np.array([self._fold_loss(fold, idx, "balanced_error") for fold in self._folds[:self.n_first]])

    def error(self, mask: np.ndarray) -> float:
        """Inner cross-validated loss E_CV(s), Eq. (4): the mean of ``loss`` over all inner folds."""
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return 1.0
        return float(np.mean([self._fold_loss(fold, idx, self.loss) for fold in self._folds]))

    def evaluate(self, mask: np.ndarray) -> tuple[float, float]:
        """Return (F, E_CV) for a binary mask of length N; counts as one evaluation."""
        self.n_evals += 1
        return self.score(mask)

    def score(self, mask: np.ndarray) -> tuple[float, float]:
        """(F, E_CV) without counting an evaluation, for the panel returned after the search."""
        mask = np.asarray(mask, dtype=bool)
        key = None
        if self._cache is not None:
            key = np.packbits(mask).tobytes()   # compact, hashable form of the mask
            hit = self._cache.get(key)
            if hit is not None:
                return hit
        e = self.error(mask)
        size = mask.sum()
        f = self.alpha * e + (1.0 - self.alpha) * size / self.size_ref
        if self.budget_penalty and size > self.K_max:
            f += self.budget_penalty * (size - self.K_max) / self.K_max
        out = (float(f), e)
        if key is not None:
            self._cache[key] = out
        return out

    def __call__(self, mask: np.ndarray) -> float:
        """Return F only; shorthand for ``evaluate(mask)[0]``."""
        return self.evaluate(mask)[0]
