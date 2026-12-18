"""Evaluation metrics of the Phase 2 revision: balanced accuracy and feature-subset stability.

Balanced accuracy (BA) is the mean of the per-class recalls, so every class counts equally no
matter how small it is (lung has an imbalance ratio of 23.2). Classes absent from ``y_true`` are
left out of the mean.

Stability compares the gene subsets A_1, ..., A_F that one method selects on the F outer folds of
one run (each fold has a different training part):

* ``kuncheva``: pairwise Kuncheva index (revision guide Eq. 2) for subsets of equal size K,
      KI(A, B) = (|A n B| - K^2/D) / (K - K^2/D),
  0 = the overlap expected by chance, 1 = identical subsets.
* ``nogueira``: the stability estimator of Nogueira, Sechidis and Brown (JMLR 18(174), 2018).
  It accepts subsets of different sizes and equals the mean pairwise Kuncheva index when all sizes
  are equal (checked in tests/test_metrics.py), so it is the size-robust form of Kuncheva used for
  methods whose subset size varies between folds.
* ``jaccard``: mean pairwise |A n B| / |A u B|, for every method.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def balanced_accuracy(y_true, y_pred, n_classes: int | None = None) -> float:
    """Mean per-class recall over the classes present in ``y_true``."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0:
        return float("nan")
    classes = np.unique(y_true) if n_classes is None else [c for c in range(n_classes) if np.any(y_true == c)]
    return float(np.mean([np.mean(y_pred[y_true == c] == c) for c in classes]))


def _as_sets(subsets) -> list[frozenset]:
    return [frozenset(int(g) for g in s) for s in subsets]


def kuncheva(subsets, D: int) -> float:
    """Mean pairwise Kuncheva index of equal-size subsets of {0, ..., D-1} (guide Eq. 2).

    Raises:
        ValueError: if the subsets differ in size (use ``nogueira``), or K is 0 or D.
    """
    sets = _as_sets(subsets)
    if len(sets) < 2:
        return float("nan")
    sizes = {len(s) for s in sets}
    if len(sizes) != 1:
        raise ValueError(f"Kuncheva needs equal subset sizes, got {sorted(sizes)}; use nogueira()")
    K = sizes.pop()
    if K in (0, D):
        raise ValueError("Kuncheva is undefined for K = 0 or K = D")
    e = K * K / D
    return float(np.mean([(len(a & b) - e) / (K - e) for a, b in combinations(sets, 2)]))


def nogueira(subsets, D: int) -> float:
    """Stability estimator of Nogueira et al. (2018) for subsets of any size.

    Phi = 1 - mean_f s_f^2 / ((k/D)(1 - k/D)), where s_f^2 is the unbiased variance of the
    selection indicator of gene f over the M subsets and k is the mean subset size.
    """
    sets = _as_sets(subsets)
    M = len(sets)
    if M < 2:
        return float("nan")
    Z = np.zeros((M, D), dtype=bool)
    for i, s in enumerate(sets):
        Z[i, list(s)] = True
    p = Z.mean(axis=0)
    s2 = M / (M - 1) * p * (1.0 - p)
    kbar = Z.sum(axis=1).mean()
    denom = (kbar / D) * (1.0 - kbar / D)
    if denom == 0:
        return float("nan")
    return float(1.0 - s2.mean() / denom)


def jaccard(subsets) -> float:
    """Mean pairwise Jaccard similarity (two empty subsets count as identical)."""
    sets = _as_sets(subsets)
    if len(sets) < 2:
        return float("nan")
    return float(np.mean([len(a & b) / len(a | b) if (a or b) else 1.0 for a, b in combinations(sets, 2)]))
