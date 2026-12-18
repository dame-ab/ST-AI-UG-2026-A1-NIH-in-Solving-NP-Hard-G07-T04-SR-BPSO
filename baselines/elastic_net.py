"""Elastic Net baseline (Phase 2 revision R4): elastic-net-penalised logistic regression under the
common K_max gene cap (decision D8).

* Fitted on the z-scored outer-training part with scikit-learn's saga solver (multinomial for more
  than two classes), penalty lambda * (rho ||w||_1 + (1 - rho) / 2 ||w||_2^2) with C = 1 / lambda.
  A gene is selected if any class weight is non-zero.
* rho = 0.5 (``elastic_net.l1_ratio``). One mixing value, not a grid: saga is slow on microarray
  data (15-27 s per warm-started path on lung), so a three-value grid would roughly triple a cost
  that is already the largest of the selectors. Documented as a deviation from D8.
* The path runs from lambda_max / rho (all weights zero) down to ``lambda_ratio * lambda_max / rho``
  on ``n_lambdas`` log-spaced points, warm-started, and stops once the support exceeds
  ``stop_factor * K_max`` genes: past that point no path point can satisfy the cap.
* Capped operating point: among the path points whose full-training support has 1..K_max genes,
  the one with the best inner-CV balanced accuracy of the model's own predictions, on the inner
  folds shared with every method (ties: larger lambda, i.e. the sparser model). The outer test
  fold is used once, for the reported accuracies (own classifier and 3-NN on the selected genes).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from analysis.metrics import balanced_accuracy
from baselines.lasso import capped_index, lambda_grid
from common.knn import knn_predict, zscore_stats

DEFAULTS = {"l1_ratio": 0.5, "n_lambdas": 30, "lambda_ratio": 1e-2, "max_iter": 1000, "tol": 1e-3,
            "stop_factor": 2}


def _path(Xz, y, lambdas, rho, seed, max_iter, tol, stop_at=None, upto=None):
    """Warm-started fits along ``lambdas``. Returns (coefficient tuples, supports,
    number of convergence warnings); stops after the first support larger than ``stop_at`` or after
    index ``upto``."""
    m = LogisticRegression(l1_ratio=rho, solver="saga", C=1.0 / lambdas[0], max_iter=max_iter, tol=tol,
                           warm_start=True, random_state=seed)
    coefs, supports, n_warn = [], [], 0
    for i, lam in enumerate(lambdas):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            m.set_params(C=1.0 / lam)
            m.fit(Xz, y)
        n_warn += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        coefs.append((m.coef_.copy(), m.intercept_.copy(), m.classes_.copy()))
        supports.append(np.any(m.coef_ != 0.0, axis=0))
        if (stop_at is not None and supports[-1].sum() > stop_at) or (upto is not None and i >= upto):
            break
    return coefs, np.array(supports), n_warn


def _predict(coef, X):
    W, b, classes = coef
    s = X @ W.T + b
    if W.shape[0] == 1:                                       # binary: one weight vector
        return classes[(s[:, 0] > 0).astype(int)]
    return classes[np.argmax(s, axis=1)]


def run_elastic_net_fold(X_tr, y_tr, X_te, y_te, inner_folds, n_classes: int, seed: int, cfg: dict) -> dict:
    """Elastic Net (capped at K_max genes) on one outer fold; same record layout as Lasso."""
    ec = {**DEFAULTS, **cfg.get("elastic_net", {})}
    rho, cap, k = ec["l1_ratio"], cfg["srbpso"]["K_max"], cfg["fitness"]["knn_k"]
    mu, sd = zscore_stats(X_tr)
    Xz_tr, Xz_te = (X_tr - mu) / sd, (X_te - mu) / sd
    lambdas = lambda_grid(Xz_tr, y_tr, n_classes, ec["n_lambdas"], ec["lambda_ratio"]) / rho

    coefs, supports, n_warn = _path(Xz_tr, y_tr, lambdas, rho, seed, ec["max_iter"], ec["tol"],
                                    stop_at=ec["stop_factor"] * cap)
    sizes = supports.sum(axis=1)
    last = len(coefs) - 1
    inner_bacc = np.zeros((len(inner_folds), last + 1))
    for a, (tr, va) in enumerate(inner_folds):
        m_in, s_in = zscore_stats(X_tr[tr])
        Xa, Xb = (X_tr[tr] - m_in) / s_in, (X_tr[va] - m_in) / s_in
        c_in, _, w = _path(Xa, y_tr[tr], lambdas, rho, seed, ec["max_iter"], ec["tol"], upto=last)
        n_warn += w
        for b, c in enumerate(c_in):
            inner_bacc[a, b] = balanced_accuracy(y_tr[va], _predict(c, Xb), n_classes)
        inner_bacc[a, len(c_in):] = np.nan
    cv = np.nanmean(inner_bacc, axis=0)
    best = capped_index(sizes, cv, cap)

    genes = np.flatnonzero(supports[best])
    pred_own = _predict(coefs[best], Xz_te)
    if genes.size:
        pred_knn = knn_predict(X_tr[:, genes], y_tr, X_te[:, genes], n_classes, k)
    else:
        pred_knn = np.full(len(y_te), np.bincount(y_tr, minlength=n_classes).argmax())
    return {
        "test_acc": float(np.mean(pred_own == y_te)),
        "test_bacc": balanced_accuracy(y_te, pred_own, n_classes),
        "test_acc_knn": float(np.mean(pred_knn == y_te)),
        "test_bacc_knn": balanced_accuracy(y_te, pred_knn, n_classes),
        "n_selected": int(genes.size),
        "selected": genes.tolist(),
        "cv_index": int(best),
        "l1_ratio": rho,
        "path": {"lambda": lambdas[: last + 1].tolist(), "size": sizes.tolist(), "inner_cv_bacc": cv.tolist()},
        "convergence_warnings": int(n_warn),
        "y_test": np.asarray(y_te).tolist(),
        "y_pred": pred_own.tolist(),
        "y_pred_knn": pred_knn.tolist(),
    }
