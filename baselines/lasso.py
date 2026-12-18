"""B1 - Lasso (L1-regularised logistic regression), the Topic 04 baseline (paper Section 4.1).

* Fitted on the z-scored outer-training part over a grid of ``n_lambdas`` log-spaced
  regularisation strengths lambda, from lambda_max (all coefficients zero) down to
  ``lambda_ratio * lambda_max``. scikit-learn's ``C`` is 1 / lambda.
* Solver: liblinear (L1 primal). For C > 2 classes it is applied one-vs-rest; a gene is selected
  if any class weight is non-zero.
* Lasso-CV picks lambda by inner cross-validated accuracy on the same inner folds as the wrapper
  (ties -> larger lambda, i.e. the sparser model).
* Lasso-matched picks the lambda whose support size is closest to, and not larger than, the
  subset size returned by SR-BPSO in the same run and fold. Because that target is only known
  after SR-BPSO has run, the whole path (support size and both test accuracies for every lambda)
  is logged here, and the matching is done in ``analysis/stats.py``.
* Phase 2 (campaign v2, ``lasso.select = "capped_bacc"``): the reported operating point is the one
  with the best inner-CV *balanced* accuracy among the path points whose full-training support has
  1..K_max genes (the common cap, D8; ties -> larger lambda). The v1 rule (``"cv_acc"``, the
  default) is kept so v1 stays reproducible, and the uncapped v1 choice is logged as
  ``cv_index_uncapped`` for reference.
* Every operating point is evaluated twice: with Lasso's own predictions and with the 3-NN
  wrapper classifier on the selected genes.

scikit-learn is used here only because Lasso is an external baseline, not a metaheuristic.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier

from analysis.metrics import balanced_accuracy
from common.knn import knn_predict, zscore_stats


def lambda_grid(Xz: np.ndarray, y: np.ndarray, n_classes: int, n_lambdas: int, ratio: float) -> np.ndarray:
    """Decreasing lambdas. lambda_max = max_j,c |x_j^T (y_c - mean(y_c))| on z-scored X, the smallest
    lambda at which the L1-logistic solution (unpenalised intercept) is all-zero."""
    Y = np.eye(n_classes)[y]
    if n_classes == 2:
        Y = Y[:, 1:]
    lam_max = float(np.abs(Xz.T @ (Y - Y.mean(axis=0))).max())
    lam_max = max(lam_max, 1e-12)
    return lam_max * np.logspace(0.0, np.log10(ratio), n_lambdas)


def _make_model(C: float, n_classes: int, seed: int, max_iter: int, tol: float):
    """Unfitted L1 logistic regression (liblinear); wrapped one-vs-rest for more than two classes."""
    base = LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C, max_iter=max_iter, tol=tol,
                              random_state=seed)
    return base if n_classes == 2 else OneVsRestClassifier(base)


def _support(model, n_classes: int) -> np.ndarray:
    """Boolean length-N mask of genes with a non-zero weight in any class."""
    if n_classes == 2:
        coef = model.coef_
    else:
        coef = np.vstack([est.coef_ for est in model.estimators_])
    return np.any(coef != 0.0, axis=0)


def fit_path(Xz: np.ndarray, y: np.ndarray, lambdas: np.ndarray, n_classes: int, seed: int,
             max_iter: int, tol: float):
    """Fit one model per lambda. Returns (models, supports (L x N bool), n_convergence_warnings)."""
    models, supports, n_warn = [], [], 0
    for lam in lambdas:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            m = _make_model(1.0 / lam, n_classes, seed, max_iter, tol).fit(Xz, y)
        n_warn += sum(issubclass(w.category, ConvergenceWarning) for w in caught)
        models.append(m)
        supports.append(_support(m, n_classes))
    return models, np.array(supports), n_warn


def _knn_pred_on_support(X_tr, y_tr, X_te, support, n_classes, k):
    """3-NN test predictions on the selected genes; an empty support predicts the training majority."""
    idx = np.flatnonzero(support)
    if idx.size == 0:
        return np.full(X_te.shape[0], np.bincount(y_tr, minlength=n_classes).argmax())
    return knn_predict(X_tr[:, idx], y_tr, X_te[:, idx], n_classes, k)


def run_lasso_fold(X_tr, y_tr, X_te, y_te, inner_folds, n_classes: int, seed: int, cfg: dict) -> dict:
    """Run B1 on one outer fold.

    Args:
        X_tr, y_tr: outer-training part (raw values; z-scored here with its own statistics).
        X_te, y_te: outer test fold, used only for the final test accuracies.
        inner_folds: the same inner folds the wrapper methods use, relative to ``X_tr``.
        n_classes: number of classes C.
        seed: solver seed (100 q + f).
        cfg: experiment configuration (``lasso`` and ``fitness`` sections).

    Returns:
        A fold record with the Lasso-CV operating point (accuracies, size, selected genes), the
        whole regularisation path for the later Lasso-matched analysis, and the number of solver
        convergence warnings.
    """
    lcfg = cfg["lasso"]
    k = cfg["fitness"]["knn_k"]
    mu, sd = zscore_stats(X_tr)
    Xz_tr, Xz_te = (X_tr - mu) / sd, (X_te - mu) / sd
    lambdas = lambda_grid(Xz_tr, y_tr, n_classes, lcfg["n_lambdas"], lcfg["lambda_ratio"])

    # ---- inner CV accuracy of every lambda (Lasso's own predictions) ------------------------
    inner_acc = np.zeros((len(inner_folds), len(lambdas)))
    inner_bacc = np.zeros_like(inner_acc)
    n_warn = 0
    for a, (tr, va) in enumerate(inner_folds):
        m_in, s_in = zscore_stats(X_tr[tr])
        Xa, Xb = (X_tr[tr] - m_in) / s_in, (X_tr[va] - m_in) / s_in
        models, _, w = fit_path(Xa, y_tr[tr], lambdas, n_classes, seed, lcfg["max_iter"], lcfg["tol"])
        n_warn += w
        for b, m in enumerate(models):
            pred = m.predict(Xb)
            inner_acc[a, b] = np.mean(pred == y_tr[va])
            inner_bacc[a, b] = balanced_accuracy(y_tr[va], pred, n_classes)
    cv_acc = inner_acc.mean(axis=0)
    cv_bacc = inner_bacc.mean(axis=0)
    best_uncapped = int(np.flatnonzero(cv_acc == cv_acc.max())[0])  # first = largest lambda = sparsest

    # ---- full path on the outer-training part, tested once on the outer test fold -----------
    models, supports, w = fit_path(Xz_tr, y_tr, lambdas, n_classes, seed, lcfg["max_iter"], lcfg["tol"])
    n_warn += w
    sizes = supports.sum(axis=1)
    select = lcfg.get("select", "cv_acc")
    if select == "capped_bacc":
        best = capped_index(sizes, cv_bacc, cfg["srbpso"]["K_max"])
    elif select == "cv_acc":
        best = best_uncapped
    else:
        raise ValueError(f"unknown lasso.select {select!r}")
    pred_lasso = [m.predict(Xz_te) for m in models]
    pred_knn = [_knn_pred_on_support(X_tr, y_tr, X_te, s, n_classes, k) for s in supports]
    acc_lasso = np.array([np.mean(p == y_te) for p in pred_lasso])
    acc_knn = np.array([np.mean(p == y_te) for p in pred_knn])
    bacc_lasso = np.array([balanced_accuracy(y_te, p, n_classes) for p in pred_lasso])
    bacc_knn = np.array([balanced_accuracy(y_te, p, n_classes) for p in pred_knn])

    return {
        "test_acc": float(acc_lasso[best]),          # Lasso-CV, Lasso's own classifier
        "test_acc_knn": float(acc_knn[best]),        # Lasso-CV genes, 3-NN classifier
        "test_bacc": float(bacc_lasso[best]),
        "test_bacc_knn": float(bacc_knn[best]),
        "n_selected": int(sizes[best]),
        "selected": np.flatnonzero(supports[best]).tolist(),
        "cv_index": best,
        "cv_index_uncapped": best_uncapped,
        "select": select,
        "path": {
            "lambda": lambdas.tolist(),
            "size": sizes.tolist(),
            "inner_cv_acc": cv_acc.tolist(),
            "inner_cv_bacc": cv_bacc.tolist(),
            "test_acc": acc_lasso.tolist(),
            "test_acc_knn": acc_knn.tolist(),
            "test_bacc": bacc_lasso.tolist(),
            "test_bacc_knn": bacc_knn.tolist(),
        },
        "convergence_warnings": int(n_warn),
    }


def capped_index(sizes, cv_score, cap: int) -> int:
    """Index of the best ``cv_score`` among path points with 1 <= size <= ``cap``.

    Ties go to the smaller index (larger lambda, sparser model). If no point qualifies, the point
    with the smallest positive size is used, or index 0 when every point is empty.
    """
    sizes = np.asarray(sizes)
    score = np.asarray(cv_score, dtype=float)
    ok = np.flatnonzero((sizes >= 1) & (sizes <= cap) & ~np.isnan(score[: sizes.size]))
    if ok.size:
        s = score[ok]
        return int(ok[np.flatnonzero(s == s.max())[0]])
    pos = np.flatnonzero(sizes >= 1)
    return int(pos[np.argmin(sizes[pos])]) if pos.size else 0


def match_index(path_sizes, target: int) -> int:
    """Lasso-matched operating point: the lambda whose support size is closest to, and not larger
    than, ``target`` (ties -> larger lambda). lambda_max gives size 0, so one always exists."""
    sizes = np.asarray(path_sizes)
    ok = np.flatnonzero(sizes <= target)
    if ok.size == 0:
        return 0
    best_size = sizes[ok].max()
    return int(ok[sizes[ok] == best_size][0])
