"""Offline unit tests for the pure SR-BPSO update operators (paper Eqs. 7-10).

Uses synthetic arrays only, so no dataset download is needed and the file runs in milliseconds.
Run:  python -m tests.test_operators"""
from __future__ import annotations

import numpy as np

from srbpso.engine import flip, inertia, transfer, velocity_bound, velocity_update

T = 100
W_MAX, W_MIN = 0.9, 0.4
V_MAX, V_END = 4.0, 1.0


def test_inertia_endpoints_and_monotone():
    assert np.isclose(inertia(0, T, W_MAX, W_MIN), W_MAX)
    assert np.isclose(inertia(T, T, W_MAX, W_MIN), W_MIN)
    ws = [inertia(t, T, W_MAX, W_MIN) for t in range(T + 1)]
    assert all(a >= b for a, b in zip(ws, ws[1:]))


def test_velocity_bound_endpoints_and_fixed_variant():
    assert np.isclose(velocity_bound(0, T, V_MAX, V_END), V_MAX)
    assert np.isclose(velocity_bound(T, T, V_MAX, V_END), V_END)
    # Ablation V2 sets v_end = v_max, so the bound stays constant.
    assert all(np.isclose(velocity_bound(t, T, V_MAX, V_MAX), V_MAX) for t in range(T + 1))


def test_transfer_is_zero_at_rest_symmetric_and_bounded():
    assert transfer(np.array([0.0]))[0] == 0.0
    v = np.linspace(-V_MAX, V_MAX, 81)
    p = transfer(v)
    assert np.allclose(p, transfer(-v))                                 # V-shaped: even function
    assert np.all((p >= 0.0) & (p <= np.tanh(V_MAX)))
    assert np.isclose(transfer(np.array([V_MAX]))[0], 0.9993, atol=1e-4)
    assert np.isclose(transfer(np.array([V_END]))[0], 0.7616, atol=1e-4)


def test_flip_never_changes_bits_with_zero_velocity():
    rng = np.random.default_rng(0)
    s = rng.random(50) < 0.5
    u = rng.random(50)
    assert np.array_equal(flip(s, np.zeros(50), u), s)


def test_flip_rule_follows_u_below_transfer():
    s = np.array([0, 1, 0, 1], bool)
    v = np.array([1.0, 1.0, -1.0, -1.0])                                # |tanh| = 0.7616
    u = np.array([0.5, 0.5, 0.9, 0.9])
    assert np.array_equal(flip(s, v, u), [1, 0, 0, 1])


def test_velocity_update_clamps_to_bound():
    n = 6
    s = np.zeros(n, bool)
    best = np.ones(n, bool)
    vbar = 1.5
    v_new = velocity_update(np.full(n, 10.0), s, best, best, 0.9, 2.0, 2.0, np.ones(n), np.ones(n), vbar)
    assert np.allclose(v_new, vbar)
    v_new = velocity_update(np.full(n, -10.0), best, s, s, 0.9, 2.0, 2.0, np.ones(n), np.ones(n), vbar)
    assert np.allclose(v_new, -vbar)


def test_velocity_update_is_pure_inertia_at_bests():
    s = np.array([1, 0, 1], bool)
    v = np.array([0.3, -0.2, 0.1])
    r = np.full(3, 0.7)
    v_new = velocity_update(v, s, s, s, 0.5, 2.0, 2.0, r, r, V_MAX)
    assert np.allclose(v_new, 0.5 * v)
    assert v.tolist() == [0.3, -0.2, 0.1]                                # input not mutated


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
