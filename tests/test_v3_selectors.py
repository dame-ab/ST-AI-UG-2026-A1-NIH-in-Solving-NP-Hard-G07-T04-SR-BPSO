"""Offline tests of the three ranking selectors of Study 3b (PREREGISTRATION_v3.md, Section 9, C22) on
synthetic data: SVM-RFE, stability selection, random-forest importance.

Run:  python -m tests.test_v3_selectors"""
from __future__ import annotations

import json
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC, l1_min_c

import baselines._ranking as ranking
import baselines.stability_selection as stab
from analysis.metrics import balanced_accuracy
from baselines._ranking import best_first, run_ranking_fold
from baselines.rf_importance import rf_ranking
from baselines.stability_selection import binary_targets, stability_scores
from baselines.svm_rfe import n_to_remove, svm_rfe_ranking
from common.config import ROOT, load_config
from common.cv import inner_splits
from common.knn import knn_predict
from experiments.methods import get
from experiments.run import run_fold

NAMES = ("svm_rfe", "stability_selection", "rf_importance")
MRMR_KEYS = {"test_acc", "test_bacc", "n_selected", "selected", "K_grid", "inner_cv_bacc", "y_test", "y_pred"}
CFG = load_config(ROOT / "configs" / "v3.json")


def _data(n_per_class=(14, 12), N=70, seed=0, shift=1.5):
    """Gaussian data on different scales; gene 3 is constant, class c shifts genes 10+2c and 11+2c."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.repeat(np.arange(len(n_per_class)), n_per_class))
    X = rng.normal(size=(y.size, N))
    for c in range(len(n_per_class)):
        X[np.ix_(y == c, [10 + 2 * c, 11 + 2 * c])] += shift
    X = X * rng.uniform(0.5, 20, size=N) + rng.uniform(-5, 5, size=N)
    X[:, 3] = 7.0
    return X, y


def _naive_z(X):
    Z = np.zeros_like(X)
    for j in range(X.shape[1]):
        sd = X[:, j].std()
        Z[:, j] = (X[:, j] - X[:, j].mean()) / (sd if sd > 0 else 1.0)
    return Z


class _DS:
    def __init__(self, X, y):
        self.X, self.y, self.C, self.N = X, y, int(y.max()) + 1, X.shape[1]
        self.name, self.low_expression_filter = "toy", False


def _run(name, X, y, n_train, cfg=CFG):
    """The method through the campaign runner; the first ``n_train`` samples are the training part."""
    idx = np.arange(y.size)
    return run_fold(name, _DS(X, y), idx[:n_train], idx[n_train:], 99, 2, cfg)


def _naive_rfe(X, y):
    """Plain loop over Python lists, weights rebuilt from the dual coefficients of every class pair."""
    Z, left, removed = _naive_z(X), list(range(X.shape[1])), []
    while left:
        if len(left) == 1:
            removed.append(left.pop())
            break
        m = SVC(kernel="linear", C=1).fit(Z[:, left], y)
        start = np.concatenate([[0], np.cumsum(m.n_support_)])
        score = np.zeros(len(left))
        C = len(m.classes_)
        for a in range(C):
            for b in range(a + 1, C):
                w = np.zeros(len(left))
                for i in range(start[a], start[a + 1]):
                    w += m.dual_coef_[b - 1, i] * m.support_vectors_[i]
                for i in range(start[b], start[b + 1]):
                    w += m.dual_coef_[a, i] * m.support_vectors_[i]
                score += w ** 2
        n = len(left)
        target = max(50, n - max(1, n // 10)) if n > 50 else n - 1
        for _, minus_j in sorted((s, -j) for s, j in zip(score, left))[: n - target]:
            removed.append(-minus_j)
            left.remove(-minus_j)
    return removed[::-1]


def test_rfe_equals_a_naive_implementation():
    for sizes in [(14, 12), (9, 8, 7), (7, 6, 6, 5)]:
        X, y = _data(sizes, N=90, seed=len(sizes))
        # the constant gene has weight 0 up to rounding in both versions, so it is always last
        assert svm_rfe_ranking(X, y).tolist() == _naive_rfe(X, y), sizes


def test_rfe_removal_schedule():
    def path(n):
        out = [n]
        while out[-1] > 1:
            out.append(out[-1] - n_to_remove(out[-1], 0.1, 50))
        return out
    assert path(70)[:14] == [70, 63, 57, 52, 50, 49, 48, 47, 46, 45, 44, 43, 42, 41]
    assert path(51)[:3] == [51, 50, 49] and path(8) == [8, 7, 6, 5, 4, 3, 2, 1]
    for n in range(51, 21000):
        assert n_to_remove(n, 0.1, 50) == min(max(1, n // 10), n - 50)
    p = path(20000)
    assert 50 in p and p[p.index(50):] == list(range(50, 0, -1))


def test_rfe_ties_keep_the_smaller_index():
    X, y = _data((14, 12), N=60)
    X = np.hstack([X, X, X[:, 3:4]])                  # every gene twice, the constant one three times
    order = svm_rfe_ranking(X, y).tolist()
    assert sorted(order) == list(range(121))
    pos = np.argsort(order)
    assert np.all(pos[:60] < pos[60:120]) and pos[3] < pos[63] < pos[120]
    assert order[-3:] == [3, 63, 120]


def test_rfe_finds_the_shifted_genes_and_ignores_scale():
    X, y = _data((20, 20, 20), shift=4.0)
    order = svm_rfe_ranking(X, y)
    assert set(order[:6].tolist()) == {10, 11, 12, 13, 14, 15}
    assert np.array_equal(order, svm_rfe_ranking(X * 4.0, y))          # power of two: exact z-scores


def _naive_stability(X, y, C, seed):
    Z, N = _naive_z(X), X.shape[1]
    freq, sums, n_models = [0] * N, [0.0] * N, 0
    sss = StratifiedShuffleSplit(n_splits=100, train_size=0.5, random_state=seed)
    for half, _ in sss.split(np.zeros(len(y)), y):
        selected = set()
        for c in ([1] if C == 2 else range(C)):
            t = np.array([1 if v == c else 0 for v in y[half]])
            if t.sum() == 0:
                continue
            c_min = l1_min_c(Z[half], t, loss="log")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                m = LogisticRegression(l1_ratio=1, solver="liblinear", C=10 * c_min, random_state=seed)
                w = m.fit(Z[half], t).coef_[0]
            n_models += 1
            for j in range(N):
                sums[j] += abs(w[j])
                if w[j] != 0:
                    selected.add(j)
        for j in selected:
            freq[j] += 1
    return freq, [s / n_models for s in sums]


def test_stability_frequencies_equal_a_naive_loop():
    for sizes in [(14, 12), (10, 9, 8)]:
        X, y = _data(sizes, N=40, seed=5)
        C = len(sizes)
        count, weight, _ = stability_scores(X, y, C, 9902)
        freq, mean_abs = _naive_stability(X, y, C, 9902)
        assert count.tolist() == freq and np.allclose(weight, mean_abs, rtol=1e-12, atol=0)
        assert 0 < count.max() <= 100 and count[3] == 0 and weight[3] == 0
        naive_order = sorted(range(40), key=lambda j: (-freq[j], -mean_abs[j], j))
        assert best_first(count, weight).tolist() == naive_order


def test_stability_targets_and_absent_classes():
    assert [t.tolist() for t in binary_targets(np.array([0, 1, 1]), 2)] == [[0, 1, 1]]
    assert [t.tolist() for t in binary_targets(np.array([0, 2, 2]), 3)] == [[1, 0, 0], [0, 1, 1]]
    assert len(binary_targets(np.array([0, 1, 2, 3]), 4)) == 4
    assert binary_targets(np.array([1, 1]), 2) == [] and binary_targets(np.array([1, 1]), 3) == []


def test_stability_with_very_small_classes():
    X, y = _data((12, 9, 2), N=30)                    # one member of class 2 in every half
    count, weight, _ = stability_scores(X, y, 3, 1)
    assert count.max() <= 100 and np.isfinite(weight).all() and count.sum() > 0
    X, y = _data((12, 9, 1), N=30)                    # no stratified half exists: a clear error, no guess
    try:
        stability_scores(X, y, 3, 1)
    except ValueError as e:
        assert "class" in str(e)
    else:
        raise AssertionError("a class with one member must be refused")


def test_stability_skips_a_class_missing_from_a_subsample():
    X, y = _data((10, 9, 8), N=30)
    halves = [np.flatnonzero(y != 2)[:12], np.flatnonzero(y == 0)]     # class 2 absent; one class only

    class Split:
        def __init__(self, **_):
            pass

        def split(self, *_):
            return [(h, None) for h in halves]
    real, stab.StratifiedShuffleSplit = stab.StratifiedShuffleSplit, Split
    try:
        count, weight, _ = stability_scores(X, y, 3, 0)
    finally:
        stab.StratifiedShuffleSplit = real
    assert count.max() == 1 and np.array_equal(count > 0, weight > 0)


def test_rf_equals_the_library_on_raw_values():
    X, y = _data((10, 9, 8))
    imp = RandomForestClassifier(n_estimators=500, random_state=9902).fit(X, y).feature_importances_
    assert rf_ranking(X, y, 9902).tolist() == sorted(range(70), key=lambda j: (-imp[j], j))
    X = np.hstack([np.full((27, 4), 2.0), X])         # genes that cannot split: importance 0
    assert rf_ranking(X, y, 1)[-5:].tolist() == [0, 1, 2, 3, 7]


def test_best_first_tie_rules():
    assert best_first(np.array([1, 3, 3, 0, 3])).tolist() == [1, 2, 4, 0, 3]
    assert best_first(np.array([5, 5, 9, 5]), np.array([0.1, 0.4, 0.0, 0.4])).tolist() == [2, 1, 3, 0]


def test_panel_size_is_the_smallest_of_the_best():
    X, y = _data((20, 20), N=60, shift=0.8)
    X_tr, y_tr, X_te, y_te = X[:30], y[:30], X[30:], y[30:]
    folds, fixed = inner_splits(y_tr, 99, 5), np.random.default_rng(1).permutation(60)
    rec = run_ranking_fold(lambda A, b: fixed, X_tr, y_tr, X_te, y_te, folds, 2, CFG)
    cv = [np.mean([balanced_accuracy(y_tr[va], knn_predict(X_tr[tr][:, fixed[:K]], y_tr[tr],
                                                           X_tr[va][:, fixed[:K]], 2, 3), 2)
                   for tr, va in folds]) for K in range(5, 51, 5)]
    assert rec["K_grid"] == list(range(5, 51, 5)) and np.allclose(rec["inner_cv_bacc"], cv)
    K = rec["K_grid"][rec["inner_cv_bacc"].index(max(rec["inner_cv_bacc"]))]
    assert rec["selected"] == sorted(fixed[:K].tolist())
    # constant genes only: every size is equally good, so the smallest one wins
    flat = run_ranking_fold(lambda A, b: np.arange(60), 0 * X_tr, y_tr, 0 * X_te, y_te, folds, 2, CFG)
    assert len(set(flat["inner_cv_bacc"])) == 1 and flat["n_selected"] == 5


def test_panel_size_tie_is_not_decided_by_rounding():
    """0.3 + 0.2 + 0.1 < 0.1 + 0.2 + 0.3 as floats; on paper it is a tie, so the smaller size wins."""
    X, y = _data((20, 20), N=60, shift=0.8)
    first, second = (0.3, 0.2, 0.1), (0.1, 0.2, 0.3)               # K = 5 and K = 10, per fold
    assert np.mean(np.array(first)) < np.mean(np.array(second))
    values = iter([v for a, b in zip(first, second) for v in (a, b, *[0.0] * 8)] + [0.5])
    real = ranking.balanced_accuracy
    ranking.balanced_accuracy = lambda *args: next(values)
    try:
        rec = run_ranking_fold(lambda A, b: np.arange(60), X[:30], y[:30], X[30:], y[30:],
                               inner_splits(y[:30], 99, 5)[:3], 2, CFG)
    finally:
        ranking.balanced_accuracy = real
    assert rec["inner_cv_bacc"][0] < rec["inner_cv_bacc"][1] and rec["n_selected"] == 5


def test_constant_genes_become_zero_and_are_never_selected():
    X, y = _data((16, 16), N=40, shift=1.5)
    X = X[:31].copy()
    y = y[:31]
    X[:, 5], X[:, 6] = 0.1, 7.3
    assert X[:, 5].std() > 0 or X[:, 6].std() > 0                  # the rounding this test is about
    Z = ranking.zscore(X)
    assert (Z[:, [3, 5, 6]] == 0).all() and np.allclose(np.delete(Z, [3, 5, 6], axis=1).std(axis=0), 1)
    count, weight, _ = stability_scores(X, y, 2, 7)
    assert count.max() > 0 and not count[[3, 5, 6]].any() and not weight[[3, 5, 6]].any()


def _spy_rankings(name, X, y, n_train):
    """(orders, sample counts) of every ranking made in one fold, plus the fold record."""
    seen, real = [], ranking.run_ranking_fold

    def spying(rank, *args):
        def spy(A, b):
            order = rank(A, b)
            seen.append((len(b), order.tolist()))
            return order
        return real(spy, *args)
    module = __import__(f"baselines.{name}", fromlist=["x"])
    module.run_ranking_fold = spying
    try:
        rec = _run(name, X, y, n_train)
    finally:
        module.run_ranking_fold = real
    return seen, rec


def test_rankings_never_see_test_or_validation_samples():
    X, y = _data((16, 16), N=55, seed=3)
    n_tr, rng = 24, np.random.default_rng(8)
    folds = inner_splits(y[:n_tr], 99, 5)
    for name in NAMES:
        base, rec = _spy_rankings(name, X, y, n_tr)
        assert [n for n, _ in base] == [len(tr) for tr, _ in folds] + [n_tr]
        # other test samples and labels: the same rankings, the same panel
        X2, y2 = X.copy(), y.copy()
        X2[n_tr:] = rng.normal(size=X2[n_tr:].shape) * 100
        y2[n_tr:] = 1 - y2[n_tr:]
        again, rec2 = _spy_rankings(name, X2, y2, n_tr)
        assert again == base and rec2["selected"] == rec["selected"], name
        assert rec2["inner_cv_bacc"] == rec["inner_cv_bacc"], name
        # other values in the validation rows of fold 0: only the ranking of fold 0 stays the same
        X3 = X.copy()
        X3[folds[0][1]] = rng.normal(size=(len(folds[0][1]), X.shape[1])) * 100
        third, _ = _spy_rankings(name, X3, y, n_tr)
        assert third[0] == base[0] and third[1] != base[1] and third[-1] != base[-1], name


def test_deterministic_and_seeded():
    X, y = _data((12, 11, 10), N=60, seed=4)
    before = X.copy()
    for name in NAMES:
        a, b = (_run(name, X, y, 24) for _ in range(2))
        assert {**a, "time_s": 0} == {**b, "time_s": 0}, name
    assert np.array_equal(X, before)
    assert rf_ranking(X, y, 1).tolist() != rf_ranking(X, y, 2).tolist()
    assert not np.array_equal(stability_scores(X, y, 3, 1)[1], stability_scores(X, y, 3, 2)[1])


def test_records_and_registration():
    for sizes, N in [((16, 16), 60), ((12, 11, 10), 60), ((14, 12), 22)]:       # 22: fewer than 50 genes
        X, y = _data(sizes, N=N)
        for name in NAMES:
            rec = _run(name, X, y, 24)
            assert MRMR_KEYS <= set(rec) and rec["seed"] == 9902
            assert set(rec) - MRMR_KEYS - {"fold", "seed", "n_train", "n_test", "K_in", "time_s"} == (
                {"convergence_warnings"} if name == "stability_selection" else set())
            assert rec["selected"] == sorted(set(rec["selected"])) and max(rec["selected"]) < N
            assert rec["n_selected"] == len(rec["selected"]) and rec["n_selected"] in {*rec["K_grid"], N}
            assert len(rec["y_pred"]) == len(rec["y_test"]) == y.size - 24
            json.dumps(rec)
    for name in NAMES:
        settings = get(name).effective_config(CFG)[name]
        assert settings and json.loads(json.dumps(settings)) == settings


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
