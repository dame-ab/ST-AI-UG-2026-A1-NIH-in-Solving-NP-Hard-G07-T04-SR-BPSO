"""Gene relevance (paper Eq. 5) and relevance-seeded inclusion probabilities (Eq. 6).

a_j  = one-way ANOVA F-statistic of gene j on D_tr
phi_j = eps + (1 - eps) * (a_j - min a) / (max a - min a)
p_j  = min{1, k0 * phi_j / sum_l phi_l}

Edge cases fixed by the paper:
* a constant gene receives a_j = 0;
* zero within-class but positive between-class variance -> phi_j = 1 (a_j = +inf);
* if all a_j are equal, phi_j = 1 for every gene.
"""
from __future__ import annotations

import numpy as np


def anova_f(X: np.ndarray, y: np.ndarray, n_classes: int) -> np.ndarray:
    """One-way ANOVA F per column. Returns +inf where within = 0 < between, 0 for constant genes."""
    n, _ = X.shape
    C = n_classes
    mean = X.mean(axis=0)
    between = np.zeros(X.shape[1])
    within = np.zeros(X.shape[1])
    for c in range(C):
        Xc = X[y == c]
        if Xc.shape[0] == 0:
            continue
        mc = Xc.mean(axis=0)
        between += Xc.shape[0] * (mc - mean) ** 2
        within += ((Xc - mc) ** 2).sum(axis=0)
    between /= max(C - 1, 1)
    within /= max(n - C, 1)
    # Treat round-off as exact zero, relative to the gene's total sum of squares; otherwise a
    # gene whose classes are perfectly separated could get a huge but finite F instead of +inf.
    scale = ((X - mean) ** 2).sum(axis=0)
    tiny = 1e-12 * np.maximum(scale, 1e-300)
    within = np.where(within * max(n - C, 1) <= tiny, 0.0, within)
    between = np.where(between * max(C - 1, 1) <= tiny, 0.0, between)
    a = np.zeros_like(between)
    pos = within > 0
    a[pos] = between[pos] / within[pos]
    a[(~pos) & (between > 0)] = np.inf
    return a


def relevance(a: np.ndarray, eps_phi: float) -> np.ndarray:
    """Min-max scale ANOVA scores to relevance weights phi in [eps_phi, 1] (Eq. 5).

    ``eps_phi > 0`` keeps every gene selectable, even the least relevant one.
    """
    phi = np.ones_like(a, dtype=float)
    finite = np.isfinite(a)
    if finite.any():
        lo, hi = a[finite].min(), a[finite].max()
        if hi > lo:
            phi[finite] = eps_phi + (1.0 - eps_phi) * (a[finite] - lo) / (hi - lo)
        # else: all finite a_j equal -> phi = 1 (already set)
    return phi            # infinite a_j -> phi_j = 1


def seeding_probabilities(phi: np.ndarray, k0: float) -> np.ndarray:
    """Per-gene inclusion probabilities of the initial swarm (Eq. 6).

    The probabilities sum to about ``k0``, so an initial particle selects about ``k0`` genes.
    """
    # Slightly less than k0 when some p_j are clipped at 1. Example: phi = [0.01, 0.0595, 0.109,
    # 0.505, 1.0], k0 = 2 gives p = [0.012, 0.071, 0.129, 0.600, 1.0 (clipped from 1.188)].
    return np.minimum(1.0, k0 * phi / phi.sum())


def rank_genes(a: np.ndarray) -> np.ndarray:
    """Genes by decreasing ANOVA F (inf first), ties by smaller index. Used by the F-500 filter (B5)."""
    key = np.where(np.isinf(a), np.finfo(float).max, a)
    return np.lexsort((np.arange(a.size), -key))
