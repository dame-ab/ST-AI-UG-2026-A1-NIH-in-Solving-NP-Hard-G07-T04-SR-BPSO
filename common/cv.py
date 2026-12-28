"""Nested stratified cross-validation splits (paper Table 3, Section 4.1).

For run q the outer split into K_out = min(5, n_min) folds and the inner split of every
outer-training part into K_in = min(3, n_min_tr) folds are both drawn with seed q. Every method
uses the same splits, so all results are paired by run and fold.

Campaign v3 adds repeated inner splits for the search fitness and the hold-out splits of Study 2
(PREREGISTRATION_v3.md, Sections 1 and 3).
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split


def _n_min(y: np.ndarray) -> int:
    """Size of the smallest class in ``y`` (0 for an empty label vector)."""
    return int(np.bincount(y).min()) if y.size else 0


def outer_splits(y: np.ndarray, q: int, K_out_max: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Outer stratified folds of run ``q``.

    Args:
        y: class labels of the whole dataset.
        q: run index; used as the shuffling seed so every method sees the same folds.
        K_out_max: upper bound on the number of folds (5 in Table 3).

    Returns:
        A list of ``(train_idx, test_idx)`` pairs, one per outer fold.

    Raises:
        ValueError: if the smallest class has fewer than two samples.
    """
    k = min(K_out_max, _n_min(y))
    if k < 2:
        raise ValueError(f"smallest class has {_n_min(y)} samples; need >= 2 for outer CV")
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=q)
    return [(tr, te) for tr, te in skf.split(np.zeros(len(y)), y)]


def inner_splits(y_tr: np.ndarray, q: int, K_in_max: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner folds of one outer-training part; indices are relative to ``y_tr``.

    Classes that are absent from ``y_tr`` are ignored when the number of folds is chosen.

    Raises:
        ValueError: if the smallest training class has fewer than two samples.
    """
    counts = np.bincount(y_tr)
    counts = counts[counts > 0]
    k = min(K_in_max, int(counts.min()))
    if k < 2:
        raise ValueError(f"smallest training class has {counts.min()} samples; need >= 2 for inner CV")
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=q)
    return [(tr, va) for tr, va in skf.split(np.zeros(len(y_tr)), y_tr)]


def repeated_inner_splits(y_tr: np.ndarray, q: int, f: int, K_in_max: int,
                          n_repeats: int = 1) -> list[tuple[np.ndarray, np.ndarray]]:
    """``n_repeats`` independent inner splits in one list (Section 1, C1).

    Repeat 1 uses seed q, so it is the split of ``inner_splits``; repeat r > 1 uses
    100000 (r - 1) + 100 q + f.
    """
    if n_repeats < 1:
        raise ValueError(f"K_in_repeats must be at least 1, got {n_repeats}")
    seeds = [q] + [100_000 * (r - 1) + optimizer_seed(q, f) for r in range(2, n_repeats + 1)]
    return [fold for seed in seeds for fold in inner_splits(y_tr, seed, K_in_max)]


def holdout_split(y_tr: np.ndarray, seed: int, frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Stratified hold-out of the outer-training part: ``(rest_idx, holdout_idx)``, both sorted (C6)."""
    rest, hold = train_test_split(np.arange(len(y_tr)), test_size=frac, stratify=y_tr, random_state=seed)
    return np.sort(rest), np.sort(hold)


def control_subsample(y_tr: np.ndarray, rest: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Stratified subsample of ``rest`` with ``size`` samples, as sorted indices into ``y_tr`` (C6)."""
    sample, _ = train_test_split(rest, train_size=int(size), stratify=y_tr[rest], random_state=seed)
    return np.sort(sample)


def optimizer_seed(q: int, f: int) -> int:
    """Seed of every optimiser in run q, outer fold f (Table 3): 100 q + f."""
    return 100 * q + f
