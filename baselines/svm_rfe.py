"""SVM-RFE + 3-NN (Study 3b, PREREGISTRATION_v3.md, Section 9, C22), after Guyon et al. (2002).

Genes are z-scored on the training part that is ranked (a constant gene becomes 0). Until one gene
is left, ``SVC(kernel="linear", C=1)`` is fitted on the remaining genes; the score of a gene is the
sum of its squared weights over all rows of ``coef_`` (one row per pair of classes).

* More than 50 genes left: the lowest 10% are removed (rounded down, at least one, never going
  below 50). 50 or fewer: one gene is removed. With 50 genes or fewer at the start, all steps
  remove one gene.
* The ranking is the reverse order of removal. The specification does not order the genes that
  leave in one step: we take them out from the lowest score up. This touches only rank 51 and
  below, which no panel uses.
* Equal scores: the larger gene index is removed first, so the smaller index survives. Scores are
  compared without a tolerance. Genes with identical columns (colon has some) have equal weights by
  definition, but the matrix product behind ``coef_`` can round them differently depending on their
  position. They therefore all get the score computed for the first of them, so that this rule and
  not the rounding decides.

The panel size is chosen in baselines/_ranking.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.svm import SVC

from baselines._ranking import run_ranking_fold, zscore

SETTINGS = {"C": 1.0, "drop_fraction": 0.1, "single_from": 50}


def n_to_remove(n_left: int, drop_fraction: float, single_from: int) -> int:
    """Number of genes removed in one step when ``n_left`` genes remain."""
    if n_left <= single_from:
        return 1
    return min(max(1, int(drop_fraction * n_left)), n_left - single_from)


def first_identical(Z: np.ndarray) -> np.ndarray:
    """For every column, the smallest index of a column with exactly the same values."""
    seen: dict[bytes, int] = {}
    return np.array([seen.setdefault(col.tobytes(), j) for j, col in enumerate(Z.T)], dtype=int)


def svm_rfe_ranking(X: np.ndarray, y: np.ndarray, settings: dict = SETTINGS) -> np.ndarray:
    """All gene indices, best first."""
    Z = zscore(X)
    twin = first_identical(Z)
    left = np.arange(X.shape[1])                                   # always in increasing order
    removed = []
    while left.size > 1:
        coef = SVC(kernel="linear", C=settings["C"]).fit(Z[:, left], y).coef_
        score = (coef ** 2).sum(axis=0)
        # of identical genes the smallest index is always still there, because it leaves last
        score = score[np.searchsorted(left, twin[left])]
        worst_first = np.lexsort((-left, score))                   # tie -> larger index leaves first
        out = worst_first[:n_to_remove(left.size, settings["drop_fraction"], settings["single_from"])]
        removed.append(left[out])
        left = np.delete(left, out)
    return np.concatenate([*removed, left])[::-1]


def run_svm_rfe_fold(X_tr, y_tr, X_te, y_te, inner_folds, n_classes: int, seed: int, cfg: dict) -> dict:
    """SVM-RFE + 3-NN on one outer fold (``seed`` is unused: the method is deterministic)."""
    return run_ranking_fold(lambda X, y: svm_rfe_ranking(X, y, cfg["svm_rfe"]),
                            X_tr, y_tr, X_te, y_te, inner_folds, n_classes, cfg)
