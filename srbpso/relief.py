"""ReliefF gene weights (Phase 2 revision R1), from scratch in NumPy.

ReliefF (Kononenko, 1994; Robnik-Sikonja and Kononenko, 2003) rewards a gene that differs between an
instance and its nearest neighbours of *other* classes (misses) and penalises a gene that differs
between the instance and its nearest neighbours of the *same* class (hits):

    W_j = sum_i [ - sum_{h in H_i} diff_j(i, h) / (n |H_i|)
                  + sum_{C != y_i} P(C) / (1 - P(y_i)) * sum_{m in M_i(C)} diff_j(i, m) / (n |M_i(C)|) ]

with diff_j(a, b) = |x_aj - x_bj| / (max_j - min_j) over the given data (0 for a constant gene),
|H_i| = min(k, n_{y_i} - 1) nearest hits, |M_i(C)| = min(k, n_C) nearest misses of class C, and
P(C) the class prior. Every instance is used (m = n), so the weights are deterministic. Distances
are Manhattan distances on the range-scaled genes, the usual ReliefF choice; neighbour ties are
broken by the smaller sample index. They are computed in blocks of at most BLOCK_BYTES, so the memory
need does not grow with n^2 times the chunk width; the result is bit-identical for every block size.

Leakage: the function only ever sees the array it is given. The engine passes the outer-training
part D_tr, so the outer test fold never influences the weights.
"""
from __future__ import annotations

import numpy as np


BLOCK_BYTES = 16 * 2**20       # size limit of the temporary (rows x n x genes) difference block


def _scaled(X: np.ndarray) -> np.ndarray:
    """Copy of ``X`` with every gene scaled to [0, 1]."""
    lo, hi = X.min(axis=0), X.max(axis=0)
    rng = hi - lo
    rng = np.where(rng == 0, 1.0, rng)          # constant gene -> all diffs 0
    Xs = X - lo
    Xs /= rng                                   # in place: one copy of X instead of two
    return Xs


def _block_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Manhattan distances between the rows of ``A`` and ``B``; frees its large temporary on return."""
    diff = A[:, None, :] - B[None, :, :]
    return np.abs(diff, out=diff).sum(axis=2)


def _manhattan(Xs: np.ndarray, chunk: int = 256, max_bytes: int = BLOCK_BYTES) -> np.ndarray:
    """Pairwise Manhattan distances (n x n), accumulated over gene chunks and blocks of rows.

    The gene chunks fix the order of the floating-point sums, so ``chunk`` must stay 256 to reproduce
    campaign v2. The row blocks only bound the memory: each distance is summed on its own.
    """
    n, N = Xs.shape
    rows = max(1, max_bytes // (n * chunk * Xs.itemsize))
    D = np.zeros((n, n))
    for a in range(0, N, chunk):
        B = Xs[:, a:a + chunk]
        for r in range(0, n, rows):
            D[r:r + rows] += _block_distances(B[r:r + rows], B)
    return D


def relieff(X: np.ndarray, y: np.ndarray, n_classes: int, k: int = 10) -> np.ndarray:
    """ReliefF weight of every gene (length N; higher = more relevant; may be negative).

    Args:
        X: training expression matrix (n x N); never include test samples.
        y: training labels in 0..n_classes-1.
        n_classes: number of classes C.
        k: neighbours per class (10 is the usual default).
    """
    y = np.asarray(y)
    n, N = X.shape
    Xs = _scaled(np.asarray(X, dtype=float))
    D = _manhattan(Xs)
    prior = np.bincount(y, minlength=n_classes) / n
    order = np.argsort(D, axis=1, kind="stable")       # neighbours by distance, ties -> smaller index
    W = np.zeros(N)
    for i in range(n):
        nbrs = order[i][order[i] != i]
        yi = y[i]
        hits = nbrs[y[nbrs] == yi][:k]
        if hits.size:
            W -= np.abs(Xs[hits] - Xs[i]).mean(axis=0) / n
        for c in range(n_classes):
            if c == yi or prior[c] == 0:
                continue
            miss = nbrs[y[nbrs] == c][:k]
            if miss.size:
                W += prior[c] / (1.0 - prior[yi]) * np.abs(Xs[miss] - Xs[i]).mean(axis=0) / n
    return W
