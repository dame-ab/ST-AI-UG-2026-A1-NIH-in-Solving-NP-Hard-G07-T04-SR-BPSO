"""Random-forest importance + 3-NN (Study 3b, PREREGISTRATION_v3.md, Section 9, C22).

One ``RandomForestClassifier(n_estimators=500, random_state=100 q + f)`` is fitted on the training
part that is ranked, with the values as they are (no z-scoring). Genes are ranked by the mean
decrease in Gini impurity (``feature_importances_``); ties, for example genes that no tree uses, go
to the smaller gene index. There is no recursive elimination. The same seed is used for every
inner training part and for D_tr. The panel size is chosen in baselines/_ranking.py.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from baselines._ranking import best_first, run_ranking_fold

SETTINGS = {"n_estimators": 500}


def rf_ranking(X: np.ndarray, y: np.ndarray, seed: int, settings: dict = SETTINGS) -> np.ndarray:
    """All gene indices, best first."""
    forest = RandomForestClassifier(n_estimators=settings["n_estimators"], random_state=seed).fit(X, y)
    return best_first(forest.feature_importances_)


def run_rf_importance_fold(X_tr, y_tr, X_te, y_te, inner_folds, n_classes: int, seed: int, cfg: dict) -> dict:
    """Random-forest importance + 3-NN on one outer fold; ``seed`` = 100 q + f."""
    return run_ranking_fold(lambda X, y: rf_ranking(X, y, seed, cfg["rf_importance"]),
                            X_tr, y_tr, X_te, y_te, inner_folds, n_classes, cfg)
