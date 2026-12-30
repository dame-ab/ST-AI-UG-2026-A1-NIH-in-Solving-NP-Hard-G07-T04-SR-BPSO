"""Offline tests of EN-NSGA-II (PREREGISTRATION_v3.md, Section 10, C24) on synthetic data.
Run:  python -m tests.test_v3_en_nsga2"""
from __future__ import annotations

import inspect
import json
import math

import numpy as np
from sklearn.linear_model import ElasticNet

import baselines.en_nsga2 as en
from baselines.en_nsga2 import SETTINGS
from common.config import ROOT, load_config
from common.cv import outer_splits
from experiments.methods import get
from experiments.run import build_wrapper, run_fold


class _DS:
    """Minimal dataset object for run_fold."""
    name, low_expression_filter = "toy", False

    def __init__(self, X, y):
        self.X, self.y, self.C, self.N = X, y, int(y.max()) + 1, X.shape[1]


def _toy(sizes=(20, 20), N=150, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(len(sizes)), sizes)
    X = rng.normal(size=(y.size, N))
    X[:, 3] += 1.5 * y
    X[:, 7] -= 1.2 * (y == y.max())
    return X, y


def _inputs(X, y, **settings):
    cfg = get("en_nsga2").effective_config(load_config(ROOT / "configs" / "v3.json"))
    cfg = {**cfg, "en_nsga2": {**cfg["en_nsga2"], **settings}}
    fit, ctx = build_wrapper(X, y, int(y.max()) + 1, 99, 1, cfg, "toy")
    return fit, ctx, cfg


def _run(X, y, seed=9901, **settings):
    fit, ctx, cfg = _inputs(X, y, **settings)
    return en.en_nsga2(fit, ctx, np.random.default_rng(seed), cfg), fit


def _panels(N, *genes):
    S = np.zeros((len(genes), N), dtype=bool)
    for i, g in enumerate(genes):
        S[i, list(g)] = True
    return S


def _choose(S, F, top_k=10):
    mask, info = en.choose_panel(S, np.array(F, dtype=float), top_k, SETTINGS["omega"])
    return np.flatnonzero(mask).tolist(), info


# ---- naive reference implementations ------------------------------------------------------------
def _naive_fronts(F):
    left, fronts = set(range(len(F))), []
    while left:
        front = {i for i in left if not any(all(F[j] <= F[i]) and any(F[j] < F[i]) for j in left)}
        fronts.append(front)
        left -= front
    return fronts


def _naive_crowding(F, front):
    d = {i: 0.0 for i in front}
    for k in range(F.shape[1]):
        order = sorted(front, key=lambda i: F[i, k])
        span = (F[order[-1], k] - F[order[0], k]) or 1.0
        for pos, i in enumerate(order):
            inner = 0 < pos < len(order) - 1
            d[i] += (F[order[pos + 1], k] - F[order[pos - 1], k]) / span if inner else math.inf
    return [d[i] for i in front]


# ---- settings -----------------------------------------------------------------------------------
def test_settings_are_the_preregistered_ones():
    assert SETTINGS == {"en_alpha": 0.01, "en_l1_ratio": 0.5, "en_max_iter": 5000, "epsilon": 1e-12,
                        "population": 60, "generations": 49, "crossover_rate": 0.9, "gamma": 0.85,
                        "init_factor": 20.0, "mutation_factor": 1.0, "K_max": 50, "knee_top_k": 10,
                        "omega": [0.5, 0.25, 0.25], "round_decimals": 12}
    assert json.loads(json.dumps(SETTINGS)) == SETTINGS
    assert get("en_nsga2").effective_config({})["en_nsga2"] == SETTINGS


# ---- prior --------------------------------------------------------------------------------------
def _reference_beta(X, target):
    Z = (X - X.mean(0)) / X.std(0)
    return np.abs(ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000).fit(Z, target.astype(float)).coef_)


def test_prior_with_two_classes_is_one_regression():
    X, y = _toy()
    w, info = en.elastic_net_prior(X, y, 2, SETTINGS)
    a = _reference_beta(X, y) + 1e-12
    assert np.allclose(w, a / a.sum(), rtol=1e-9, atol=0) and math.isclose(w.sum(), 1.0)
    assert (w > 0).all() and len(info["prior_n_iter"]) == 1 and int(np.argmax(w)) in (3, 7)


def test_prior_with_more_classes_sums_one_vs_rest():
    X, y = _toy((14, 12, 10, 9))
    w, info = en.elastic_net_prior(X, y, 4, SETTINGS)
    a = sum(_reference_beta(X, y == c) for c in range(4)) + 1e-12
    assert np.allclose(w, a / a.sum(), rtol=1e-9, atol=0) and len(info["prior_n_iter"]) == 4


def test_all_zero_weights_give_a_uniform_prior():
    assert np.array_equal(en.weights_from_coefficients(np.zeros(8), 1e-12), np.full(8, 0.125))
    X, y = _toy()
    w, info = en.elastic_net_prior(X, y, 2, {**SETTINGS, "en_alpha": 1e6})
    assert info["prior_nonzero"] == 0 and np.allclose(w, 1 / w.size, rtol=1e-12) and np.ptp(w) == 0


# ---- operators ----------------------------------------------------------------------------------
def test_cap_keeps_the_highest_weights_and_ties_go_to_the_smaller_index():
    w = np.array([0.1, 0.3, 0.1, 0.3, 0.1, 0.1])
    s = np.array([1, 0, 1, 1, 1, 1], dtype=bool)
    assert np.flatnonzero(en.cap_panel(s, w, 3)).tolist() == [0, 2, 3]
    assert np.array_equal(en.cap_panel(s, w, 5), s)
    big = en.cap_panel(np.ones(200, dtype=bool), np.full(200, 1 / 200), 50)
    assert np.flatnonzero(big).tolist() == list(range(50))
    assert s.sum() == 5                                                     # the input is not modified


def test_initial_and_mutation_probabilities():
    w = np.array([0.9, 0.1, 0.0, 0.0])
    p = en.initial_probability(w, 0.85, 20)
    assert np.allclose(en.initial_probability(w, 0.85, 1), 0.85 * w + 0.15 / 4) and p[0] == 1.0
    assert np.allclose(p[2:], 20 * 0.15 / 4)
    N = 400
    w = np.zeros(N)
    w[0] = 1.0
    rng = np.random.default_rng(1)
    flips = np.array([en.guided_mutation(np.ones(N, dtype=bool), w, 1 / N, rng) for _ in range(4000)])
    assert flips[:, 0].all()                                                # 1 - w_0 = 0: never flipped
    assert abs((~flips).sum(1).mean() - (N - 1) / N) < 0.08                 # about one flip per child


def test_empty_panels_get_the_best_gene():
    w = np.array([0.2, 0.4, 0.4])
    assert np.flatnonzero(en.fill_empty(np.zeros(3, dtype=bool), w)).tolist() == [1]
    S = en.guided_population(50, np.array([0.2, 0.4, 0.4]), 0.85, 0.0, np.random.default_rng(0))
    assert (S == np.array([False, True, False])).all()


def test_crossover_swaps_the_tails():
    a, b = np.ones(10, dtype=bool), np.zeros(10, dtype=bool)
    rng, cuts = np.random.default_rng(0), set()
    for _ in range(300):
        c, d = en.one_point_crossover(a, b, rng)
        cut = int(c.sum())
        assert c[:cut].all() and np.array_equal(d, ~c)
        cuts.add(cut)
    assert cuts == set(range(1, 9))


# ---- NSGA-II ------------------------------------------------------------------------------------
def test_sorting_and_crowding_against_naive_versions():
    rng = np.random.default_rng(3)
    for trial in range(60):
        F = rng.random((40, 3)) if trial % 2 else rng.integers(0, 5, (40, 3)) / 4   # half with many ties
        fronts = en.non_dominated_sort(F)
        assert [set(f) for f in fronts] == _naive_fronts(F) and sum(map(len, fronts)) == 40
        for front in fronts:
            assert np.allclose(en.crowding_distance(F, front), _naive_crowding(F, front))


def test_survival_takes_whole_fronts_then_the_least_crowded():
    F = np.array([[0, 4, 0], [1, 2.9, 0], [2, 2, 0], [4, 0, 0], [5, 5, 0], [0.1, 3.9, 0]])
    F[:, 2] = F[:, 0]                                  # same end points in every objective
    S = np.eye(6, dtype=bool)
    kept = lambda n: {int(np.argmax(s)) for s in en.survival(S, F, n).S}
    assert kept(5) == {0, 1, 2, 3, 5} and kept(6) == set(range(6))
    # crowding of the inner points: 5 -> (1 + 1.1 + 1)/4, 1 -> 3 * 1.9/4, 2 -> (3 + 2.9 + 3)/4
    assert kept(4) == {0, 1, 2, 3} and kept(3) == {0, 2, 3}


def test_tournament_prefers_rank_then_crowding():
    pop = en.Population(np.eye(3, dtype=bool), np.zeros((3, 3)), np.array([1, 0, 0]), np.array([9.0, 1.0, 2.0]))
    wins = np.bincount([en.tournament(pop, np.random.default_rng(s)) for s in range(3000)], minlength=3) / 3000
    assert np.allclose(wins, [1 / 9, 3 / 9, 5 / 9], atol=0.04)


# ---- one panel from the front -------------------------------------------------------------------
def test_choice_on_a_hand_computed_front():
    # scaled: (0,1,0) (.25,.25,0) (1,0,0); line x + y = 1; knee 0, .5/sqrt(2), 0; utility .25, .1875, .5
    S = _panels(9, range(8), (0, 1), (5,))
    F = [[0.1, 8, 0.2], [0.2, 2.75, 0.2], [0.5, 1, 0.2]]
    genes, info = _choose(S, F)
    assert genes == [0, 1] and math.isclose(info["knee_score"], 0.5 / math.sqrt(2), abs_tol=1e-11)
    assert math.isclose(info["utility"], 0.1875) and info["objectives"] == F[1]


def test_choice_only_among_the_highest_knee_scores():
    # scaled f1, f2: A(0,1) B(1,0) C(.5,.1) D(.1,.7), f3 = 0. Knee * sqrt2: 0, 0, .4, .2.
    # Utility: A .25, B .5, C .275, D .225. The best utility (D) loses if only one candidate is left.
    S = _panels(12, range(10), (0,), (1, 2), range(7))
    F = [[0, 1, 0], [1, 0, 0], [0.5, 0.1, 0], [0.1, 0.7, 0]]
    assert _choose(S, F, top_k=1)[0] == [1, 2] and _choose(S, F, top_k=2)[0] == list(range(7))


def test_duplicates_are_merged_before_the_candidates_are_taken():
    S = _panels(12, range(10), (0,), (1, 2), (1, 2), (1, 2), range(7))
    F = [[0, 1, 0], [1, 0, 0], [0.5, 0.1, 0], [0.5, 0.1, 0], [0.5, 0.1, 0], [0.1, 0.7, 0]]
    genes, info = _choose(S, F, top_k=2)                                     # unmerged, C would fill both places
    assert genes == list(range(7)) and info["front_size"] == 4


def test_one_point_front_and_constant_objectives():
    genes, info = _choose(_panels(5, (2, 4), (2, 4)), [[0.3, 0.4, 0.1]] * 2)
    assert genes == [2, 4] and info["front_size"] == 1 and info["knee_score"] == info["utility"] == 0.0
    assert np.array_equal(en.scale_objectives(np.array([[1.0, 7, 0], [3, 7, 4], [2, 7, 1]])),
                          [[0, 0, 0], [1, 0, 1], [0.5, 0, 0.25]])


def test_coinciding_end_points_give_knee_scores_of_zero():
    # panel (3,) has the lowest f1 and the lowest f2, so there is no line; (4, 5) has the lowest utility
    S = _panels(9, (3,), (4, 5), (6, 7, 8))
    F = [[0.1, 1, 1.0], [0.12, 1.2, 0.0], [0.5, 3, 0.5]]
    assert np.array_equal(en.knee_scores(en.scale_objectives(np.array(F)), 0, 0), np.zeros(3))
    genes, info = _choose(S, F)
    assert genes == [4, 5] and info["knee_score"] == 0.0
    assert _choose(S, F, top_k=1)[0] == [3]                                  # tie of knee scores: fewer genes


def test_ties_go_to_fewer_genes_then_to_the_smaller_index_list():
    same = [[0.2, 0.5, 0.1]] * 3
    assert _choose(_panels(9, (1, 8), (1, 3, 4), (1, 5)), same)[0] == [1, 5]
    assert _choose(_panels(12, (2, 3), (10, 11), (2, 10)), same, top_k=1)[0] == [2, 3]
    assert _choose(_panels(12, (10,), (9,), (1, 2)), same)[0] == [9]
    # lowest f1 reached by two panels: the end point of the line is the one with fewer genes
    S, F = _panels(9, (0, 1, 2), (0, 1), (5,)), [[0, 1, 0.0], [0, 0.5, 1.0], [1, 0, 0.0]]
    _, info = _choose(S, F, top_k=1)
    a, b, p = np.array([0, 0.5, 1]), np.array([1, 0, 0]), np.array([0, 1, 0])
    distance = np.linalg.norm(np.cross(b - a, a - p)) / np.linalg.norm(b - a)
    assert math.isclose(info["knee_score"], distance, abs_tol=1e-11) and info["objectives"] == F[0]


# ---- the whole method ---------------------------------------------------------------------------
class _Spy:
    """Wraps the fitness, records every scored panel, and allows only what the method may use."""

    def __init__(self, fit):
        self._fit, self.alpha, self.masks = fit, fit.alpha, []

    def fold_errors(self, mask):
        self.masks.append(mask.copy())
        return self._fit.fold_errors(mask)


def test_budget_panel_limits_and_result_fields():
    for sizes, N in (((20, 20), 150), ((12, 12, 11), 90), ((15, 15), 400)):
        X, y = _toy(sizes, N)
        fit, ctx, cfg = _inputs(X, y)
        spy, calls, real = _Spy(fit), [], en.PanelObjectives.__call__

        def counted(self, s):
            calls.append(int(s.sum()))
            return real(self, s)
        en.PanelObjectives.__call__ = counted
        try:
            res = en.en_nsga2(spy, ctx, np.random.default_rng(1), cfg)
        finally:
            en.PanelObjectives.__call__ = real
        assert len(calls) == res.n_evals == 3000 and fit.n_evals == 0
        assert min(calls) >= 1 and max(calls) <= 50 and 1 <= res.mask.sum() <= 50
        assert len(spy.masks) == res.extra["n_distinct_panels"] <= 3000
        errors = fit.fold_errors(res.mask)
        assert math.isclose(res.error, errors.mean(), abs_tol=1e-11)
        assert np.allclose(res.extra["objectives"], [errors.mean(), res.mask.mean(), errors.std(ddof=1)], atol=1e-11)
        assert np.allclose((res.fitness, res.error), fit.score(res.mask), atol=1e-11)        # F of Eq. (3)
        assert len(res.curve) == len(res.size_curve) == len(res.mean_size_curve) == 50
        assert all(a >= b for a, b in zip(res.curve, res.curve[1:])) and res.fitness >= res.curve[-1] - 1e-11
        assert res.mask.dtype == bool and res.mask.shape == (N,)
        json.dumps(res.extra)


def test_the_limit_is_active_when_panels_are_large():
    X, y = _toy(N=300)
    calls = []
    w = np.full(300, 1 / 300)

    def evaluate(s):
        calls.append(int(s.sum()))
        return float(-s[100:].sum()), 0.0, 0.0                               # rewards large panels
    en.search(evaluate, w, {**SETTINGS, "init_factor": 100.0}, np.random.default_rng(0))
    assert len(calls) == 3000 and max(calls) == 50 and min(calls) >= 1


def test_the_cache_changes_nothing():
    X, y = _toy(N=60)
    a, _ = _run(X, y)

    class _Forgetful(dict):
        def __contains__(self, key):
            return False
    real = en.PanelObjectives.__init__

    def without_cache(self, fitness):
        real(self, fitness)
        self._cache = _Forgetful()
    en.PanelObjectives.__init__ = without_cache
    try:
        b, _ = _run(X, y)
    finally:
        en.PanelObjectives.__init__ = real
    assert np.array_equal(a.mask, b.mask) and a.curve == b.curve and a.n_evals == b.n_evals == 3000
    assert a.extra == b.extra


def test_determinism():
    X, y = _toy((14, 13, 12))
    a, b, c = _run(X, y)[0], _run(X, y)[0], _run(X, y, seed=5)[0]
    assert np.array_equal(a.mask, b.mask) and a.curve == b.curve and a.extra == b.extra
    assert a.mean_size_curve != c.mean_size_curve


def test_objectives_do_not_depend_on_the_order_of_the_folds():
    class _Fixed:
        def __init__(self, e):
            self.e = np.array(e)

        def fold_errors(self, _):
            return self.e
    e = [0.1, 0.7, 0.30000000000000004, 0.2, 0.15]
    s = np.ones(3, dtype=bool)
    values = {en.PanelObjectives(_Fixed(np.random.default_rng(i).permutation(e)))(s) for i in range(50)}
    assert len(values) == 1


def test_the_test_fold_is_not_reachable():
    assert list(inspect.signature(en.en_nsga2).parameters) == ["fitness", "ctx", "rng", "cfg"]
    X, y = _toy((18, 17))
    cfg = load_config(ROOT / "configs" / "v3.json")
    tr, te = outer_splits(y, 99, 5)[0]
    X2, y2 = X.copy(), y.copy()
    X2[te] = 1e6 * np.random.default_rng(4).normal(size=X2[te].shape)       # other test data, other test labels
    y2[te] = 1 - y2[te]
    a, b = (run_fold("en_nsga2", _DS(XX, yy), tr, te, 99, 1, cfg) for XX, yy in ((X, y), (X2, y2)))
    for key in ("selected", "fitness", "inner_cv_error", "curve", "size_curve", "mean_size_curve", "extra"):
        assert a[key] == b[key], key
    assert a["n_evals"] == 3000 and a["seed"] == 9901 and 1 <= a["n_selected"] <= 50
    assert math.isclose(a["inner_bal_error"], a["inner_cv_error"], abs_tol=1e-11)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
