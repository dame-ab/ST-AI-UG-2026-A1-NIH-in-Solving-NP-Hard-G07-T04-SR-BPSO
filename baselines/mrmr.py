"""mRMR filter (Phase 2 revision R4), from scratch in NumPy, and the mRMR + 3-NN baseline.

mRMR with the Mutual Information Difference criterion (MID; Peng, Long and Ding, IEEE TPAMI 27(8),
2005), the variant used by the SOTA baseline of Sahu et al. (2026):

    first gene:  j_1 = argmax_j I(c; j)
    next genes:  j_t = argmax_{j not in Z} [ I(c; j) - 1/|Z| * sum_{z in Z} I(j; z) ]

I is mutual information (natural log). Mutual information needs discrete values, and neither paper
fixes the discretisation for our data, so we use an explicit, stated choice: every gene is cut
into three states at mu_j - sigma_j/2 and mu_j + sigma_j/2, with mu_j and sigma_j estimated on the
training part only (assumption A1 in REVISION_PLAN.md). Ties are broken by the smaller gene index.

Baseline (``run_mrmr_fold``): the panel size K in {5, 10, ..., K_max} is chosen by inner-CV
balanced accuracy of the 3-NN wrapper classifier. mRMR is rerun on every inner training part, so
the inner validation part never influences the ranking it is scored with. Because the greedy order
is a prefix order, one ranking of length K_max per part gives every K. Ties prefer the smaller K.
"""
from __future__ import annotations

import numpy as np

from analysis.metrics import balanced_accuracy
from common.knn import knn_predict


def discretize(X_ref: np.ndarray, X: np.ndarray | None = None) -> np.ndarray:
    """Three states {0, 1, 2} per gene, cut at mu -/+ sigma/2 of ``X_ref`` (the training part)."""
    X = X_ref if X is None else X
    mu, sd = X_ref.mean(axis=0), X_ref.std(axis=0)
    return (X > mu - sd / 2).astype(np.int8) + (X > mu + sd / 2).astype(np.int8)


def _onehot(D: np.ndarray, k: int) -> np.ndarray:
    """(n, N) codes in 0..k-1 -> (n, N, k) float32 one-hot."""
    return (D[..., None] == np.arange(k)).astype(np.float32)


def _mi_from_joint(J: np.ndarray, n: int) -> np.ndarray:
    """Mutual information from joint counts J of shape (a, N, b) -> (N,)."""
    p = J / n
    pa = p.sum(axis=2, keepdims=True)
    pb = p.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(p > 0, p * np.log(p / (pa * pb)), 0.0)
    return t.sum(axis=(0, 2))


def mrmr_mid(X_tr: np.ndarray, y_tr: np.ndarray, n_classes: int, K: int) -> np.ndarray:
    """The first ``K`` genes in mRMR-MID order (array of gene indices, best first)."""
    n, N = X_tr.shape
    K = min(K, N)
    H = _onehot(discretize(X_tr), 3)                               # (n, N, 3)
    Y = (np.asarray(y_tr)[:, None] == np.arange(n_classes)).astype(np.float32)
    relevance = _mi_from_joint(np.einsum("nc,nks->cks", Y, H), n)  # I(c; j)
    red_sum = np.zeros(N)
    chosen = np.zeros(N, dtype=bool)
    order = []
    for t in range(K):
        score = relevance - (red_sum / t if t else 0.0)
        score = np.where(chosen, -np.inf, score)
        j = int(np.flatnonzero(score == score.max())[0])           # tie -> smaller index
        order.append(j)
        chosen[j] = True
        if t + 1 < K:
            red_sum += _mi_from_joint(np.einsum("na,nks->aks", H[:, j, :], H), n)   # I(j; .)
    return np.asarray(order, dtype=int)


def run_mrmr_fold(X_tr, y_tr, X_te, y_te, inner_folds, n_classes: int, seed: int, cfg: dict) -> dict:
    """mRMR + 3-NN baseline on one outer fold (K chosen by inner-CV BA, capped at K_max).

    Args:
        X_tr, y_tr: outer-training part. X_te, y_te: outer test fold, used once at the end.
        inner_folds: the inner folds shared with every other method.
        n_classes, seed, cfg: as for every selector (``seed`` is unused: mRMR is deterministic).
    """
    k = cfg["fitness"]["knn_k"]
    K_max = cfg["srbpso"]["K_max"]
    grid = list(range(5, K_max + 1, 5)) or [K_max]
    inner_bacc = np.zeros((len(inner_folds), len(grid)))
    for a, (tr, va) in enumerate(inner_folds):
        rank = mrmr_mid(X_tr[tr], y_tr[tr], n_classes, K_max)
        for b, K in enumerate(grid):
            g = rank[:K]
            pred = knn_predict(X_tr[tr][:, g], y_tr[tr], X_tr[va][:, g], n_classes, k)
            inner_bacc[a, b] = balanced_accuracy(y_tr[va], pred, n_classes)
    cv = inner_bacc.mean(axis=0)
    best = int(np.flatnonzero(cv == cv.max())[0])                  # tie -> smaller K
    genes = mrmr_mid(X_tr, y_tr, n_classes, grid[best])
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
