"""Sanity tests for the shared infrastructure.  Run:  python -m pytest -q   (or python -m tests.test_core)"""
from __future__ import annotations

import numpy as np

from analysis.stats import holm, paired_wilcoxon
from baselines.lasso import match_index
from common.cv import inner_splits, optimizer_seed, outer_splits
from common.data import load_dataset
from common.fitness import WrapperFitness
from common.knn import knn_predict


def test_knn_matches_sklearn_on_continuous_data():
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 12))
    y = rng.integers(0, 3, size=80)
    Xtr, ytr, Xte = X[:60], y[:60], X[60:]
    sc = StandardScaler().fit(Xtr)
    ref = KNeighborsClassifier(n_neighbors=3, algorithm="brute").fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte))
    ours = knn_predict(Xtr, ytr, Xte, n_classes=3, k=3)
    assert np.array_equal(ours, ref)


def test_knn_vote_tie_goes_to_smallest_label():
    Xtr = np.array([[0.0], [1.0], [2.0], [10.0]])
    ytr = np.array([2, 1, 0, 0])
    # 3 neighbours of 1.0 -> labels {1, 2, 0}: one vote each -> smallest label 0
    assert knn_predict(Xtr, ytr, np.array([[1.0]]), n_classes=3, k=3, standardize=False)[0] == 0


def test_cv_is_stratified_and_reproducible():
    ds = load_dataset("GLIOMA")
    a = outer_splits(ds.y, 7)
    b = outer_splits(ds.y, 7)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))
    assert len(a) == 5
    test_idx = np.concatenate([te for _, te in a])
    assert np.array_equal(np.sort(test_idx), np.arange(ds.n))      # partition
    for tr, te in a:
        assert set(np.unique(ds.y[te])) == set(range(ds.C)) or np.bincount(ds.y).min() < 5
        assert len(inner_splits(ds.y[tr], 7)) == 3
    assert optimizer_seed(3, 2) == 302


def test_fitness_is_deterministic_and_matches_eq3():
    ds = load_dataset("colon")
    tr, _ = outer_splits(ds.y, 1)[0]
    inner = inner_splits(ds.y[tr], 1)
    fit = WrapperFitness(ds.X[tr], ds.y[tr], inner, ds.C, alpha=0.99, cache=False)
    mask = np.zeros(ds.N, dtype=bool)
    mask[[10, 200, 1500]] = True
    f1, e1 = fit.evaluate(mask)
    f2, e2 = fit.evaluate(mask)
    assert f1 == f2 and e1 == e2
    assert np.isclose(f1, 0.99 * e1 + 0.01 * 3 / ds.N)
    # E_CV recomputed independently with the public 3-NN
    errs = []
    for a, v in inner:
        Xa, Xv = ds.X[tr][a][:, mask], ds.X[tr][v][:, mask]
        errs.append(np.mean(knn_predict(Xa, ds.y[tr][a], Xv, ds.C) != ds.y[tr][v]))
    assert np.isclose(e1, np.mean(errs))
    assert fit.evaluate(np.zeros(ds.N, dtype=bool))[1] == 1.0
    assert fit.n_evals == 3


def test_holm_and_wilcoxon():
    adj = holm([0.01, 0.04, 0.03, float("nan")])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])
    a = {q: 0.9 + 0.001 * q for q in range(1, 31)}
    b = {q: 0.8 for q in range(1, 31)}
    p, n, d = paired_wilcoxon(a, b)
    assert n == 30 and p < 1e-6 and d > 0
    assert paired_wilcoxon(a, a)[0] == 1.0


def test_lasso_match_index():
    sizes = [0, 0, 2, 5, 5, 9, 14]
    assert match_index(sizes, 5) == 3
    assert match_index(sizes, 8) == 3
    assert match_index(sizes, 1) == 0
    assert match_index(sizes, 100) == 6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
