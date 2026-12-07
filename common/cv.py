"""Nested stratified cross-validation splits (paper Table 3, Section 4.1).

For run q the outer split into K_out = min(5, n_min) folds and the inner split of every
outer-training part into K_in = min(3, n_min_tr) folds are both drawn with seed q. Every method
uses the same splits, so all results are paired by run and fold.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold


def _n_min(y: np.ndarray) -> int:
    return int(np.bincount(y).min()) if y.size else 0


def outer_splits(y: np.ndarray, q: int, K_out_max: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    k = min(K_out_max, _n_min(y))
    if k < 2:
        raise ValueError(f"smallest class has {_n_min(y)} samples; need >= 2 for outer CV")
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=q)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(y)), y)]


def inner_splits(y_tr: np.ndarray, q: int, K_in_max: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner folds of one outer-training part; indices are relative to ``y_tr``."""
    counts = np.bincount(y_tr)
    counts = counts[counts > 0]
    k = min(K_in_max, int(counts.min()))
    if k < 2:
        raise ValueError(f"smallest training class has {counts.min()} samples; need >= 2 for inner CV")
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=q)
    return [(tr, va) for tr, va in skf.split(np.zeros(len(y_tr)), y_tr)]


def optimizer_seed(q: int, f: int) -> int:
    """Seed of every optimiser in run q, outer fold f (Table 3): 100 q + f."""
    return 100 * q + f
