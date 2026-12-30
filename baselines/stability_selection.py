"""Stability selection + 3-NN (Study 3b, PREREGISTRATION_v3.md, Section 9, C22), after Meinshausen
and Buehlmann (2010).

Genes are z-scored once, on the training part that is ranked (not again on each subsample). 100
stratified halves of that part are drawn without replacement; on each half an L1 logistic
regression (liblinear) is fitted with C = 10 c_min, where c_min = ``l1_min_c(loss="log")`` of that
model on that half: one model for two classes, one model per class against the rest otherwise.
Genes are ranked by selection frequency (a non-zero weight in any model of the subsample), then by
mean absolute weight, then by the smaller gene index.

Readings of the specification:
* "Mean absolute weight" is the mean of |w| over all fitted models of all subsamples, zeros included.
* "Two classes" refers to the classes of the dataset (``n_classes``).
* A class that is absent from a subsample gets no model there. If a subsample has a single class,
  nothing can be fitted and it selects no gene. The frequency is always out of all 100 subsamples.
* The intercept is fitted (library default), and ``l1_min_c`` takes it into account by default.
* ``StratifiedShuffleSplit`` refuses a class with one member in the training part; that error is
  not caught, because the specification has no rule for it.
* The solver runs with the default ``max_iter`` and ``tol``. Fits that stop at the iteration limit
  are used as they are and counted in the log (``convergence_warnings``).

The panel size is chosen in baselines/_ranking.py.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import l1_min_c

from baselines._ranking import best_first, run_ranking_fold, zscore

SETTINGS = {"n_subsamples": 100, "train_size": 0.5, "C_factor": 10.0}


def binary_targets(y: np.ndarray, n_classes: int) -> list[np.ndarray]:
    """0/1 targets of the models fitted on one subsample (empty if it has a single class)."""
    present = np.unique(y)
    if present.size < 2:
        return []
    positives = [1] if n_classes == 2 else present
    return [(y == c).astype(int) for c in positives]


def _abs_weights(Z: np.ndarray, t: np.ndarray, seed: int, C_factor: float) -> tuple[np.ndarray, int]:
    """|w| of one L1 model and the number of convergence warnings."""
    model = LogisticRegression(l1_ratio=1, solver="liblinear", C=C_factor * l1_min_c(Z, t, loss="log"),
                               random_state=seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(Z, t)
    stopped = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    for w in caught:
        if w not in stopped:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return np.abs(model.coef_[0]), len(stopped)


def stability_scores(X: np.ndarray, y: np.ndarray, n_classes: int, seed: int,
                     settings: dict = SETTINGS) -> tuple[np.ndarray, np.ndarray, int]:
    """Per gene: number of subsamples that select it and mean |w|; and the convergence warnings."""
    Z = zscore(X)
    split = StratifiedShuffleSplit(n_splits=settings["n_subsamples"], train_size=settings["train_size"],
                                   random_state=seed)
    count, total = np.zeros(X.shape[1], dtype=int), np.zeros(X.shape[1])
    n_models = n_warn = 0
    for half, _ in split.split(Z, y):
        hit = np.zeros(X.shape[1], dtype=bool)
        for t in binary_targets(y[half], n_classes):
            w, warned = _abs_weights(Z[half], t, seed, settings["C_factor"])
            hit |= w > 0
            total += w
            n_models += 1
            n_warn += warned
        count += hit
    return count, total / max(n_models, 1), n_warn


def run_stability_selection_fold(X_tr, y_tr, X_te, y_te, inner_folds, n_classes: int, seed: int,
                                 cfg: dict) -> dict:
    """Stability selection + 3-NN on one outer fold; ``seed`` = 100 q + f."""
    warned = []

    def rank(X, y):
        count, weight, n_warn = stability_scores(X, y, n_classes, seed, cfg["stability_selection"])
        warned.append(n_warn)
        return best_first(count, weight)

    rec = run_ranking_fold(rank, X_tr, y_tr, X_te, y_te, inner_folds, n_classes, cfg)
    return {**rec, "convergence_warnings": int(sum(warned))}
