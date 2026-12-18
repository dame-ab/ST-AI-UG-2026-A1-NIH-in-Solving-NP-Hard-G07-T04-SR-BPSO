"""Offline tests of the Phase 2 metrics and rank tests (hand-worked values, synthetic data only).
Run:  python -m tests.test_metrics"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np

from analysis.metrics import balanced_accuracy, jaccard, kuncheva, nogueira
from analysis.stats import friedman_nemenyi, nemenyi_cd, wtl_symbol


def test_balanced_accuracy_hand_worked():
    # class 0 recall 2/3, class 1 recall 1/1 -> (2/3 + 1) / 2
    assert math.isclose(balanced_accuracy([0, 0, 0, 1], [0, 0, 1, 1]), (2 / 3 + 1) / 2)
    # plain accuracy would be 0.9 here; BA exposes the missed minority class
    y = [0] * 9 + [1]
    assert math.isclose(balanced_accuracy(y, [0] * 10), 0.5)


def test_balanced_accuracy_ignores_absent_classes():
    # class 2 does not occur in y_true, so it is not averaged in
    assert math.isclose(balanced_accuracy([0, 1, 1], [0, 1, 2], n_classes=3), (1 + 0.5) / 2)


def test_kuncheva_hand_worked():
    # D = 10, K = 3, |A n B| = 2: (2 - 0.9) / (3 - 0.9)
    assert math.isclose(kuncheva([{0, 1, 2}, {0, 1, 3}], 10), 1.1 / 2.1)
    assert math.isclose(kuncheva([{4, 5}, {4, 5}, {4, 5}], 50), 1.0)


def test_kuncheva_rejects_unequal_sizes():
    try:
        kuncheva([{0, 1}, {0, 1, 2}], 10)
    except ValueError:
        return
    raise AssertionError("expected ValueError for unequal subset sizes")


def test_nogueira_equals_mean_kuncheva_for_equal_sizes():
    rng = np.random.default_rng(7)
    for _ in range(20):
        D, K, M = 60, 9, 5
        subsets = [set(rng.choice(D, K, replace=False).tolist()) for _ in range(M)]
        assert math.isclose(nogueira(subsets, D), kuncheva(subsets, D), abs_tol=1e-12)


def test_nogueira_identical_and_variable_sizes():
    assert math.isclose(nogueira([{1, 2, 3}] * 4, 100), 1.0)
    v = nogueira([{1, 2}, {1, 2, 3}, {1, 2, 3, 4}], 100)
    assert 0.0 < v < 1.0


def test_jaccard_hand_worked():
    assert math.isclose(jaccard([{0, 1, 2}, {0, 1, 3}]), 0.5)
    sets = [{0, 1}, {1, 2}, {2, 3}]
    expected = np.mean([len(a & b) / len(a | b) for a, b in combinations(sets, 2)])
    assert math.isclose(jaccard(sets), expected)


def test_nemenyi_cd_matches_demsar_table():
    # Demsar (2006) Table 5, alpha = 0.05: q = 2.728 for k = 5, so CD(5, 1) = 2.728 * sqrt(5)
    assert math.isclose(nemenyi_cd(5, 1), 2.728 * math.sqrt(5), rel_tol=1e-3)
    assert math.isclose(nemenyi_cd(10, 1) / math.sqrt(10 * 11 / 6), 3.164, rel_tol=1e-3)


def test_friedman_hand_worked():
    # method 0 always best, method 2 always worst on 3 blocks:
    # chi2 = 12 n / (k (k+1)) * sum R_j^2 - 3 n (k+1) = 3 * 14 - 36 = 6, p = exp(-3)
    X = np.array([[0.9, 0.8, 0.7], [0.95, 0.85, 0.6], [0.7, 0.65, 0.5]])
    res = friedman_nemenyi(X)
    assert res["avg_ranks"] == [1.0, 2.0, 3.0]
    assert math.isclose(res["chi2"], 6.0)
    assert math.isclose(res["p"], math.exp(-3.0))


def test_wtl_symbol():
    assert wtl_symbol(0.01, 0.02) == "+"
    assert wtl_symbol(0.01, -0.02) == "-"
    assert wtl_symbol(0.20, 0.02) == "="
    assert wtl_symbol(float("nan"), 0.02) == "n/a"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
