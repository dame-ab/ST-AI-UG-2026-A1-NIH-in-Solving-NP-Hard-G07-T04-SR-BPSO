"""SR-BPSO tests: the numerical walkthrough of paper Section 3.4 (Table 2) and engine invariants.
Run:  python -m tests.test_srbpso"""
from __future__ import annotations

import numpy as np

from common.config import load_config
from common.cv import inner_splits, outer_splits
from common.data import load_dataset
from common.fitness import WrapperFitness
from srbpso.engine import flip, inertia, sr_bpso, transfer, velocity_bound, velocity_update
from srbpso.relevance import anova_f, relevance, seeding_probabilities
from srbpso.repair import SparsityRepair


def test_walkthrough_table2():
    t, T = 10, 100
    w = inertia(t, T, 0.9, 0.4)
    vbar = velocity_bound(t, T, 4.0, 1.0)
    assert np.isclose(w, 0.85) and np.isclose(vbar, 3.7)
    s = np.array([1, 0, 0, 1], bool)
    pbest = np.array([1, 1, 0, 0], bool)
    gbest = np.array([1, 1, 1, 0], bool)
    v = np.array([0.20, 2.00, 0.50, -0.40])
    r1 = np.array([0.5, 0.7, 0.3, 0.6])
    r2 = np.array([0.4, 0.6, 0.8, 0.5])
    v_new = velocity_update(v, s, pbest, gbest, w, 2.0, 2.0, r1, r2, vbar)
    assert np.allclose(v_new, [0.17, 3.70, 2.025, -2.54])
    assert np.allclose(np.round(transfer(v_new), 4), [0.1684, 0.9988, 0.9658, 0.9876])
    s_new = flip(s, v_new, np.array([0.55, 0.30, 0.42, 0.91]))
    assert s_new.astype(int).tolist() == [1, 1, 1, 0]
    rho = np.eye(4)
    rho[0, 1] = rho[1, 0] = 0.92
    rho[0, 2] = rho[2, 0] = 0.15
    rho[1, 2] = rho[2, 1] = 0.20
    R = SparsityRepair(None, np.array([0.90, 0.75, 0.40, 0.10]), K_max=2, tau=0.8,
                       corr=lambda j, ks: rho[j, ks])
    out = R(s_new, np.random.default_rng(0))
    assert out.astype(int).tolist() == [1, 0, 1, 0]
    # V4 (no redundancy phase) keeps the two most relevant genes instead
    R4 = SparsityRepair(None, np.array([0.90, 0.75, 0.40, 0.10]), K_max=2, tau=0.8,
                        corr=lambda j, ks: rho[j, ks], redundancy=False)
    assert R4(s_new, np.random.default_rng(0)).astype(int).tolist() == [1, 1, 0, 0]


def test_repair_bounds_and_empty():
    rng = np.random.default_rng(1)
    Z = rng.normal(size=(30, 200))
    phi = rng.random(200) + 0.01
    R = SparsityRepair(Z, phi, K_max=10, tau=0.8)
    for _ in range(20):
        s = rng.random(200) < rng.random()
        out = R(s, rng)
        assert 1 <= out.sum() <= 10
        if 1 <= s.sum() <= 10:
            assert np.array_equal(out, s)
        else:
            assert not np.any(out & ~s) or s.sum() == 0   # repair only removes (or fills an empty mask)


def test_relevance_edge_cases():
    X = np.array([[1, 5, 0, 1.0], [1, 5, 0, 2.0], [1, 7, 1, 3.0], [1, 7, 1, 5.0]])
    y = np.array([0, 0, 1, 1])
    a = anova_f(X, y, 2)
    assert a[0] == 0 and np.isinf(a[1]) and np.isinf(a[2]) and np.isfinite(a[3])
    phi = relevance(a, 0.01)
    assert phi[1] == 1 and phi[2] == 1 and np.all(phi > 0)
    assert np.allclose(relevance(np.full(5, 3.0), 0.01), 1.0)
    p = seeding_probabilities(np.ones(1000), 20)
    assert np.isclose(p.sum(), 20)


def test_engine_invariants_and_reproducibility():
    cfg = load_config()
    cfg["swarm"]["T"] = 15
    ds = load_dataset("colon")
    tr, _ = outer_splits(ds.y, 1)[0]
    inner = inner_splits(ds.y[tr], 1)

    class Ctx:
        X_tr, y_tr, n_classes = ds.X[tr], ds.y[tr], ds.C

    def run(**kw):
        fit = WrapperFitness(ds.X[tr], ds.y[tr], inner, ds.C)
        return sr_bpso(fit, Ctx, np.random.default_rng(101), cfg, **kw)

    a, b = run(), run()
    assert np.array_equal(a.mask, b.mask) and a.curve == b.curve
    assert 1 <= a.mask.sum() <= cfg["srbpso"]["K_max"]
    assert len(a.curve) == cfg["swarm"]["T"] + 1
    assert all(x >= y for x, y in zip(a.curve, a.curve[1:]))          # best-so-far is monotone
    P, T, D = cfg["swarm"]["P"], cfg["swarm"]["T"], cfg["srbpso"]["Delta"]
    assert a.n_evals == P + T * P + a.extra["mutations"] <= P + T * P + T // D
    v5 = run(mutation=False)
    assert v5.extra["mutations"] == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
