"""Offline tests of the Phase 2 (campaign v2) operators on synthetic data: ReliefF prior, greedy mRMR
repair, relevance-biased flips, balanced-error fitness, the GA/SSA hybrids, and the outer-fold
leakage check of revision R6.  Run:  python -m tests.test_v2"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from analysis.metrics import balanced_accuracy
from common.config import load_config
from common.cv import inner_splits, outer_splits
from common.fitness import WrapperFitness
from common.knn import _knn_core
from common.optim import budget
from experiments.run import run_fold
from srbpso.engine import flip, flip_biased, sr_bpso
from srbpso.relief import relieff
from srbpso.repair import MRMRRepair


def _toy(n=60, N=300, seed=0):
    """Three classes; gene 0 carries the class strongly, gene 1 weakly, the rest is noise."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1, 2], n // 3)
    X = rng.normal(size=(n, N))
    X[:, 0] += 3.0 * y
    X[:, 1] += 1.5 * (y == 2)
    return X, y


def _small_cfg():
    cfg = load_config()
    cfg["swarm"]["P"], cfg["swarm"]["T"] = 8, 6
    cfg["srbpso"]["K_max"] = 10
    return cfg


@dataclass(frozen=True)
class _Ctx:
    X_tr: np.ndarray
    y_tr: np.ndarray
    n_classes: int


# ---- ReliefF ------------------------------------------------------------------------------------
def test_relieff_ranks_informative_genes_first():
    X, y = _toy()
    W = relieff(X, y, 3)
    assert list(np.argsort(-W)[:2]) == [0, 1]
    assert abs(W[2:].mean()) < 0.01                       # noise genes average out near 0


def test_relieff_constant_gene_scores_zero():
    X, y = _toy()
    X[:, 5] = 7.0
    assert relieff(X, y, 3)[5] == 0.0


# ---- greedy mRMR repair -------------------------------------------------------------------------
def _repair(N=40, n=30, K=5, seed=1, **kw):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, N))
    Z = (Z - Z.mean(0)) / Z.std(0)
    phi = rng.uniform(0.01, 1.0, N)
    return MRMRRepair(Z, phi, K, **kw), Z, phi


def test_mrmr_repair_bounds():
    R, _, _ = _repair()
    rng = np.random.default_rng(3)
    for _ in range(200):
        s = rng.random(40) < rng.uniform(0, 1)
        out = R(s, rng)
        k = int(out.sum())
        assert 1 <= k <= 5
        if s.sum() > 5:
            assert k == 5 and not np.any(out & ~s)        # exactly K_max, only genes that were on
        elif s.sum() >= 1:
            assert np.array_equal(out, s)


def test_mrmr_repair_matches_naive_greedy():
    R, Z, phi = _repair()
    s = np.zeros(40, bool)
    s[:18] = True
    out = R(s, np.random.default_rng(0))
    rho = np.abs(Z.T @ Z) / Z.shape[0]
    S = list(np.flatnonzero(s))
    while len(S) > 5:                                     # textbook loop of revision guide Eq. (1)
        scores = [phi[j] - sum(rho[j, k] for k in S if k != j) / (len(S) - 1) for j in S]
        S.remove(S[int(np.argmin(scores))])
    assert set(np.flatnonzero(out)) == set(S)


def test_mrmr_repair_drops_a_duplicate_gene():
    n = 50
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=n), rng.normal(size=n)
    Z = np.column_stack([a, a, b])
    Z = (Z - Z.mean(0)) / Z.std(0)
    R = MRMRRepair(Z, np.array([0.9, 0.9, 0.5]), K_max=2)
    out = R(np.ones(3, bool), rng)
    assert out[2] and out.sum() == 2                      # the independent gene survives


def test_mrmr_repair_cost_guard_and_v4():
    R, _, phi = _repair(K=2, guard=3)
    out = R(np.ones(40, bool), np.random.default_rng(0))
    assert out.sum() == 2 and R.n_pruned_guard == 40 - 6
    assert set(np.flatnonzero(out)) <= set(np.argsort(-phi, kind="stable")[:6])
    R4, _, phi4 = _repair(K=4, redundancy=False)
    out4 = R4(np.ones(40, bool), np.random.default_rng(0))
    assert set(np.flatnonzero(out4)) == set(np.argsort(-phi4, kind="stable")[:4])


# ---- relevance-biased flip ----------------------------------------------------------------------
def test_flip_biased_reduces_to_plain_flip_and_biases_direction():
    rng = np.random.default_rng(5)
    s = rng.random((4, 50)) < 0.5
    v = rng.normal(0, 2, (4, 50))
    u = rng.random((4, 50))
    phi = rng.uniform(0.01, 1, 50)
    assert np.array_equal(flip_biased(s, v, u, phi, 1.0), flip(s, v, u))
    # phi = 1: an off bit flips at the plain rate, an on bit at half of it (lam = 0.5)
    on, off = np.ones(1, bool), np.zeros(1, bool)
    v1, one = np.array([3.0]), np.ones(1)
    u1 = np.array([0.6 * np.tanh(3.0)])
    assert flip_biased(off, v1, u1, one, 0.5)[0]          # 0 -> 1 happens
    assert flip_biased(on, v1, u1, one, 0.5)[0]           # 1 -> 1: no flip, because 0.6 > 0.5


# ---- balanced-error fitness ---------------------------------------------------------------------
def test_balanced_fitness_matches_reported_metric():
    X, y = _toy()
    inner = inner_splits(y, 1, 3)
    fit = WrapperFitness(X, y, inner, 3, balanced=True)
    mask = np.zeros(X.shape[1], bool)
    mask[[0, 7, 9]] = True
    expected = []
    for A, ya, B, yb in fit._folds:
        pred = _knn_core(A[:, mask], ya, B[:, mask], 3, 3)
        expected.append(1.0 - balanced_accuracy(yb, pred, 3))
    assert np.isclose(fit.error(mask), np.mean(expected))


# ---- engine with the v2 operators -------------------------------------------------------------
def _run(cfg, seed=11, **kw):
    X, y = _toy()
    inner = inner_splits(y, 1, 3)
    fit = WrapperFitness(X, y, inner, 3, balanced=True)
    return sr_bpso(fit, _Ctx(X, y, 3), np.random.default_rng(seed), cfg, **kw)


def test_v2_engine_invariants_and_hybrids():
    cfg = _small_cfg()
    for kw in ({}, {"hybrid": "ga"}, {"hybrid": "ssa"}, {"biased_flip": False}):
        a, b = _run(cfg, **kw), _run(cfg, **kw)
        assert np.array_equal(a.mask, b.mask) and a.curve == b.curve        # reproducible
        assert 1 <= a.mask.sum() <= cfg["srbpso"]["K_max"]
        assert a.n_evals <= budget(cfg)                                     # same budget
        assert all(x >= z for x, z in zip(a.curve, a.curve[1:]))


# ---- leakage check (revision R6) ----------------------------------------------------------------
@dataclass
class _DS:
    X: np.ndarray
    y: np.ndarray
    C: int

    @property
    def N(self):
        return self.X.shape[1]


def test_outer_test_fold_never_influences_selection():
    """Replacing every outer-test value with noise must leave the selected genes unchanged."""
    cfg = _small_cfg()
    X, y = _toy()
    tr, te = outer_splits(y, 1, 5)[0]
    clean = _DS(X, y, 3)
    X2 = X.copy()
    X2[te] = np.random.default_rng(99).normal(50.0, 10.0, size=X2[te].shape)
    noisy = _DS(X2, y, 3)
    for method in ("srbpso", "srbpso_H1", "srbpso_H2"):
        a = run_fold(method, clean, tr, te, 1, 1, copy.deepcopy(cfg))
        b = run_fold(method, noisy, tr, te, 1, 1, copy.deepcopy(cfg))
        assert a["selected"] == b["selected"] and a["fitness"] == b["fitness"], method


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
