"""Offline tests of the campaign v3 core (PREREGISTRATION_v3.md, Sections 1-4, 6 and 8) on synthetic
data. The section behind every test is named in its docstring.  Run:  python -m tests.test_v3_core"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split

import experiments.run as runner
import srbpso.engine as engine
from analysis.metrics import balanced_accuracy
from common.config import ROOT, load_config
from common.cv import control_subsample, holdout_split, inner_splits, repeated_inner_splits
from common.fitness import WrapperFitness, brier_loss
from common.knn import knn_predict, knn_votes
from common.optim import OptResult
from experiments.methods import (CAMPAIGN_GROUPS, METHODS, PLUGINS, RNASEQ, V2_DATASETS, Method, campaign_methods,
                                 get)
from experiments.run import FoldContext, run_fold
from srbpso.engine import consensus, sr_bpso
from srbpso.relevance import relevance
from srbpso.relief import relieff
from srbpso.repair import RandomTruncationRepair

V3_CONFIG = ROOT / "configs" / "v3.json"
V2_DEFAULTS = {"loss": "balanced_error", "size_norm": "N", "budget_penalty": 0.0}


class _DS:
    """Minimal dataset object for run_fold."""

    def __init__(self, X, y):
        self.X, self.y, self.C, self.N = X, y, int(y.max()) + 1, X.shape[1]
        self.name, self.low_expression_filter = "toy", False


def _toy(sizes=(20, 20, 20), N=120, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(len(sizes)), sizes)
    X = rng.normal(size=(y.size, N))
    X[:, 0] += 2.0 * y
    X[:, 1] += 1.5 * (y == y.max())
    return X, y


def _cfg(P=8, T=6, **srbpso):
    cfg = load_config(V3_CONFIG)
    cfg["swarm"].update(P=P, T=T)
    cfg["srbpso"].update(srbpso)
    return cfg


def _split(y, q=1, f=1):
    return list(StratifiedKFold(5, shuffle=True, random_state=q).split(y, y))[f - 1]


def _fold(method, cfg=None, data=None, q=99, f=1):
    X, y = data or _toy()
    return run_fold(method, _DS(X, y), *_split(y, q, f), q, f, cfg or _cfg())


def _engine_inputs(method, cfg, X, y, q=99, f=1):
    """Fitness, context and effective configuration exactly as the runner builds them."""
    eff = get(method).effective_config(cfg)
    fit, ctx = runner.build_wrapper(X, y, int(y.max()) + 1, q, f, eff)
    return fit, ctx, eff


def _raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    return False


# ---- Section 1, item 1: repeated inner cross-validation -----------------------------------------
def test_repeat_seeds_and_first_repeat_is_the_v2_split():
    _, y = _toy()
    q, f = 7, 3
    got = repeated_inner_splits(y, q, f, 5, 3)
    assert len(got) == 15
    expected = []
    for seed in (q, 100000 + 100 * q + f, 200000 + 100 * q + f):
        expected += list(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y))
    for (a, b), (c, d) in zip(got, expected):
        assert np.array_equal(a, c) and np.array_equal(b, d)
    for (a, b), (c, d) in zip(got, inner_splits(y, q, 5)):
        assert np.array_equal(a, c) and np.array_equal(b, d)


def test_four_inner_folds_when_a_class_has_four_samples():
    _, y = _toy((20, 20, 4))
    assert len(repeated_inner_splits(y, 1, 1, 5, 3)) == 12


# ---- Section 1, items 2 and 3: loss and size term -----------------------------------------------
def test_brier_by_hand():
    # class 0: votes 3/0 -> 0, 2/1 -> 1/2 (1/9 + 1/9) = 1/9;  class 1: votes 3/0 -> 1
    votes, y = np.array([[3, 0], [2, 1], [3, 0]]), np.array([0, 0, 1])
    assert abs(brier_loss(y, votes, 3) - (1 / 18 + 1) / 2) < 1e-15
    # an absent class is not averaged in, and fewer than 3 neighbours change the denominator
    assert brier_loss(np.array([0, 0]), np.array([[2, 0, 0], [0, 2, 0]]), 2) == 0.5


def test_votes_divide_by_available_neighbours():
    votes, k = knn_votes(np.zeros((2, 1)), np.array([0, 1]), np.zeros((1, 1)), 2, 3)
    assert k == 2 and votes.tolist() == [[1, 1]]


def test_v3_fitness_formula_on_all_fifteen_folds():
    X, y = _toy()
    fit, _, eff = _engine_inputs("srbpso_v3a", _cfg(), X, y, q=4, f=2)
    assert eff["fitness"]["alpha"] == 0.9 and eff["srbpso"]["K_max"] == 50
    mask = np.zeros(X.shape[1], bool)
    mask[[0, 5, 9]] = True
    losses = []
    for tr, va in repeated_inner_splits(y, 4, 2, 5, 3):
        A, B = X[tr][:, mask], X[va][:, mask]
        mu, sd = A.mean(0), A.std(0)
        votes, k = knn_votes((A - mu) / sd, y[tr], (B - mu) / sd, 3, 3)
        per_class = [np.mean([0.5 * sum((votes[i, c] / k - (y[va][i] == c)) ** 2 for c in range(3))
                              for i in np.flatnonzero(y[va] == t)]) for t in np.unique(y[va])]
        losses.append(np.mean(per_class))
    F, E = fit.evaluate(mask)
    assert abs(E - np.mean(losses)) < 1e-12 and abs(F - (0.9 * E + 0.1 * 3 / 50)) < 1e-12
    F0, E0 = fit.evaluate(np.zeros(X.shape[1], bool))
    assert E0 == 1.0 and abs(F0 - 0.9) < 1e-15


def test_default_options_reproduce_v2_fitness_bit_for_bit():
    X, y = _toy()
    inner = inner_splits(y, 1, 5)
    a = WrapperFitness(X, y, inner, 3, balanced=True)
    b = WrapperFitness(X, y, inner, 3, balanced=True, K_max=50, **V2_DEFAULTS)
    rng = np.random.default_rng(0)
    for _ in range(20):
        m = rng.random(X.shape[1]) < 0.1
        assert a.evaluate(m) == b.evaluate(m)
    assert _raises(ValueError, WrapperFitness, X, y, inner, 3, loss="bier")
    assert _raises(ValueError, WrapperFitness, X, y, inner, 3, size_norm="K_max")     # K_max missing


def test_soft_penalty_value():
    """Section 8 (d): beta * max(0, |s| - K) / K with beta = 1, on top of the objective of the base."""
    X, y = _toy()
    for base in ("srbpso_ipk", "srbpso_v3a"):
        soft, _, eff = _engine_inputs(f"{base}_K20u_soft", _cfg(), X, y)
        plain, _, _ = _engine_inputs(f"{base}_K20u", _cfg(), X, y)
        assert eff["fitness"]["budget_penalty"] == 1.0
        for size, extra in ((1, 0.0), (20, 0.0), (21, 0.05), (60, 2.0)):
            m = np.arange(X.shape[1]) < size
            assert abs(soft.evaluate(m)[0] - plain.evaluate(m)[0] - extra) < 1e-12, (base, size)
            assert soft.evaluate(m)[1] == plain.evaluate(m)[1]


# ---- Section 1, item 4: consensus panel ---------------------------------------------------------
def test_consensus_threshold_order_and_empty():
    P, phi = 30, np.array([0.5, 0.2, 0.9, 0.9, 0.1, 1.0])
    counts = [15, 14, 20, 20, 30, 15]
    panels = np.array([[i < c for c in counts] for i in range(P)])
    assert np.flatnonzero(consensus(panels, 15, phi, 50)).tolist() == [0, 2, 3, 4, 5]   # 14 is out
    # order: count 30 (gene 4), count 20 with equal phi -> smaller index (2, 3), count 15 -> higher phi (5)
    for K, expected in ((1, [4]), (2, [2, 4]), (3, [2, 3, 4]), (4, [2, 3, 4, 5])):
        assert np.flatnonzero(consensus(panels, 15, phi, K)).tolist() == expected
    assert consensus(panels, 15, phi, None).sum() == 5                                  # no cap
    assert consensus(np.eye(6, dtype=bool), 3, phi, 50) is None                         # nothing agrees


def test_consensus_result_is_logged_and_scored_outside_the_budget():
    X, y = _toy()
    fit, ctx, eff = _engine_inputs("srbpso_v3a", _cfg(), X, y)
    seen = {}
    real = engine.consensus

    def spy(panels, n, phi, cap):
        seen.update(p=panels.copy(), n=n, cap=cap)
        return real(panels, n, phi, cap)
    engine.consensus = spy
    try:
        res = sr_bpso(fit, ctx, np.random.default_rng(1), eff)
    finally:
        engine.consensus = real
    assert seen["n"] == 4 and seen["cap"] == 50 and seen["p"].shape == (8, X.shape[1])
    if not res.extra["consensus_fallback"]:
        assert np.array_equal(res.mask, seen["p"].sum(0) >= 4)
    assert res.n_evals == 8 + 6 * 8 + res.extra["mutations"]
    assert (res.fitness, res.error) == _engine_inputs("srbpso_v3a", _cfg(), X, y)[0].evaluate(res.mask)


def test_empty_consensus_returns_the_search_best():
    X, y = _toy()
    fit, ctx, eff = _engine_inputs("srbpso_v3a", _cfg(), X, y)
    real = engine.consensus
    engine.consensus = lambda *a: None
    try:
        res = sr_bpso(fit, ctx, np.random.default_rng(1), eff)
    finally:
        engine.consensus = real
    assert res.extra["consensus_fallback"] is True
    assert res.fitness == res.curve[-1] and res.mask.sum() == res.size_curve[-1]


# ---- Sections 1 (item 5) and 3: prior scopes ----------------------------------------------------
def _relieff_calls(method, X, y, cfg=None, q=99, f=1):
    """Run the engine and record the (X, y) of every ReliefF call."""
    calls, real = [], engine.relieff
    fit, ctx, eff = _engine_inputs(method, cfg or _cfg(), X, y, q, f)
    engine.relieff = lambda A, b, C, k: calls.append((A.copy(), np.asarray(b).copy(), k)) or real(A, b, C, k)
    try:
        res = sr_bpso(fit, ctx, np.random.default_rng(ctx.seed), eff, **get(method).kwargs)
    finally:
        engine.relieff = real
    return calls, res, fit, ctx


def test_no_scope_falls_back_to_the_outer_prior():
    """Every new scope calls ReliefF on exactly its own rows, never on the whole outer-training part."""
    X, y = _toy()
    parts = [tr for tr, _ in inner_splits(y, 99, 5)]
    rest, hold = holdout_split(y, 100 * 99 + 1, 0.2)
    rows = {"srbpso": [np.arange(y.size)], "srbpso_v3a": parts, "srbpso_v3b": parts, "srbpso_ip": parts,
            "srbpso_ipk": parts, "srbpso_ipx": [hold],
            "srbpso_ipx_ctl": [control_subsample(y, rest, hold.size, 100 * 99 + 1)]}
    for method, expected in rows.items():
        calls, res, _, _ = _relieff_calls(method, X, y)
        assert len(calls) == len(expected), method
        for (A, b, k), idx in zip(calls, expected):
            assert np.array_equal(A, X[idx]) and np.array_equal(b, y[idx]) and k == 10, method
        scope = get(method).srbpso.get("prior_scope")
        assert res.extra.get("prior_scope") == scope, method


def test_unknown_or_unusable_scope_is_an_error():
    X, y = _toy()
    fit, ctx, eff = _engine_inputs("srbpso_ip", _cfg(), X, y)
    bad = copy.deepcopy(eff)
    bad["srbpso"]["prior_scope"] = "inner"
    assert _raises(ValueError, sr_bpso, fit, ctx, np.random.default_rng(0), bad)
    bare = FoldContext(X_tr=X, y_tr=y, n_classes=3, q=99, f=1, seed=9901)               # no folds, no hold-out
    for scope in ("inner_folds", "per_fold_swarms", "holdout", "holdout_ctl"):
        bad["srbpso"]["prior_scope"] = scope
        assert _raises(ValueError, sr_bpso, fit, bare, np.random.default_rng(0), bad), scope


def test_runner_refuses_a_log_whose_scope_is_not_the_configured_one():
    real = engine._priors
    engine._priors = lambda ctx, sp: ([real(ctx, {**sp, "prior_scope": "outer_train"})[0][0]], "outer_train")
    try:
        assert _raises(RuntimeError, _fold, "srbpso_ip")
    finally:
        engine._priors = real


def test_inner_folds_prior_is_the_mean_of_the_scaled_priors():
    X, y = _toy()
    _, ctx, eff = _engine_inputs("srbpso_ip", _cfg(), X, y)
    phis, scope = engine._priors(ctx, eff["srbpso"])
    expected = np.mean([relevance(relieff(X[tr], y[tr], 3, 10), 0.01) for tr, _ in ctx.inner], axis=0)
    assert scope == "inner_folds" and np.allclose(np.mean(phis, axis=0), expected, atol=0, rtol=1e-15)


def test_per_fold_prior_ignores_its_own_validation_rows():
    X, y = _toy()
    _, ctx, eff = _engine_inputs("srbpso_ipk", _cfg(), X, y)
    base, _ = engine._priors(ctx, eff["srbpso"])
    X2 = X.copy()
    X2[ctx.inner[2][1]] += 100.0
    changed, _ = engine._priors(_engine_inputs("srbpso_ipk", _cfg(), X2, y)[1], eff["srbpso"])
    assert np.array_equal(base[2], changed[2]) and not np.array_equal(base[0], changed[0])


# ---- Section 2: search pool of v3-B -------------------------------------------------------------
def test_pool_is_the_top_M_with_index_ties():
    phi = np.array([0.5, 0.9, 0.5, 0.1, 0.5, 1.0])
    assert engine._search_pool(phi, 4).tolist() == [0, 1, 2, 5]
    assert engine._search_pool(phi, 99).tolist() == list(range(6))


def test_no_gene_outside_the_pool_is_ever_evaluated():
    X, y = _toy(N=700)
    for method in ("srbpso_v3b", "srbpso_v3b_K20u", "srbpso_v3b_K20u_soft"):
        fit, ctx, eff = _engine_inputs(method, _cfg(T=14), X, y)
        eff["srbpso"]["Delta"] = 1                                   # mutate as often as possible
        phi = np.mean(engine._priors(ctx, eff["srbpso"])[0], axis=0)
        inside = np.zeros(700, bool)
        inside[np.lexsort((np.arange(700), -phi))[:500]] = True
        seen, real = np.zeros(700, bool), fit.evaluate
        fit.evaluate = lambda m: (np.logical_or(seen, m, out=seen), real(m))[1]
        res = sr_bpso(fit, ctx, np.random.default_rng(3), eff, **get(method).kwargs)
        assert res.extra["mutations"] > 0 and res.extra["search_dim"] == 500
        assert not (seen & ~inside).any() and not (res.mask & ~inside).any(), method


def test_pool_needs_the_inner_prior():
    X, y = _toy()
    fit, ctx, eff = _engine_inputs("srbpso_v3b", _cfg(), X, y)
    eff["srbpso"]["prior_scope"] = "outer_train"
    assert _raises(ValueError, sr_bpso, fit, ctx, np.random.default_rng(0), eff)


# ---- Section 3: srbpso_ipk ----------------------------------------------------------------------
def _spy_swarms(method, X, y, cfg):
    """Record the arguments and results of every (sub-)swarm of one search."""
    log, real = [], engine._swarm

    def spy(fitness, phi, Z, rng, cfg_, P, *a, **k):
        out = real(fitness, phi, Z, rng, cfg_, P, *a, **k)
        log.append((fitness, phi, Z, rng, P, out))
        return out
    engine._swarm = spy
    try:
        fit, ctx, eff = _engine_inputs(method, cfg, X, y)
        return log, sr_bpso(fit, ctx, np.random.default_rng(ctx.seed), eff, **get(method).kwargs), ctx, fit
    finally:
        engine._swarm = real


def test_sub_swarms_split_folds_and_budget():
    """30 particles over K_in = 5 and 4 folds; 3,080 and 3,070 evaluations at most (full P and T)."""
    for sizes, particles, limit in (((12, 12, 12), [6] * 5, 3080), ((12, 12, 4), [8, 8, 7, 7], 3070)):
        X, y = _toy(sizes, N=40)
        log, res, ctx, fit = _spy_swarms("srbpso_ipk", X, y, _cfg(P=30, T=100))
        assert [e[4] for e in log] == particles and len(ctx.inner) == len(particles)
        assert len({id(e[3]) for e in log}) == 1                     # one random generator for all
        assert res.n_evals == 30 + 100 * 30 + res.extra["mutations"] <= limit
        assert fit.n_evals == res.n_evals
        assert all(e[5].n_mut <= 10 for e in log)
        assert len(res.extra["sub_gbests"]) == len(particles)
        for j, (tr, va) in enumerate(ctx.inner):
            f_j, Z = log[j][0], log[j][2]
            assert len(f_j._folds) == 1 and np.array_equal(f_j._folds[0][3], y[va])
            sd = X[tr].std(0)
            assert Z.shape[0] == tr.size and np.allclose(Z, (X[tr] - X[tr].mean(0)) / sd)


def test_single_swarm_budgets():
    X, y = _toy(N=40)
    for method in ("srbpso_ip", "srbpso_v3a", "srbpso_v3b", "srbpso_ipx"):
        fit, ctx, eff = _engine_inputs(method, _cfg(P=30, T=100), X, y)
        res = sr_bpso(fit, ctx, np.random.default_rng(1), eff)
        assert res.n_evals == 3030 + res.extra["mutations"] <= 3040, method
    fit, ctx, eff = _engine_inputs("random_search_v3", _cfg(P=30, T=100), X, y)
    assert get("random_search_v3").resolve()(fit, ctx, np.random.default_rng(1), eff).n_evals == 3040


def test_ipk_panel_is_the_majority_of_the_sub_swarm_bests():
    X, y = _toy((12, 12, 4), N=40)
    log, res, ctx, _ = _spy_swarms("srbpso_ipk", X, y, _cfg())
    G = np.array([e[5].g for e in log])
    assert G.shape[0] == 4
    if (G.sum(0) >= 2).any():                                        # ceil(4 / 2) = 2
        assert np.array_equal(res.mask, G.sum(0) >= 2) and not res.extra["consensus_fallback"]


def test_ipk_fallback_ties():
    """Lowest own-fold error, then smaller panel, then lower fold; penalties do not enter."""
    pick = engine._best_sub_swarm
    assert pick([0.2, 0.1, 0.1], [1, 5, 3]) == 2
    assert pick([0.1, 0.1, 0.3], [4, 4, 1]) == 0
    X, y = _toy()
    real = engine.consensus
    engine.consensus = lambda *a: None
    try:
        log, res, _, fit = _spy_swarms("srbpso_ipk", X, y, _cfg())
    finally:
        engine.consensus = real
    best = pick([e[5].Eg for e in log], [int(e[5].g.sum()) for e in log])
    assert res.extra["consensus_fallback"] is True and np.array_equal(res.mask, log[best][5].g)
    assert res.error == fit.score(res.mask)[1]                       # scored on all inner folds


# ---- Section 3: hold-out arms -------------------------------------------------------------------
def test_holdout_and_control_rows():
    _, y = _toy((25, 14, 9))
    rest, hold = holdout_split(y, 9901, 0.2)
    a, b = train_test_split(np.arange(y.size), test_size=0.2, stratify=y, random_state=9901)
    assert np.array_equal(rest, np.sort(a)) and np.array_equal(hold, np.sort(b))
    ctl = control_subsample(y, rest, hold.size, 9901)
    assert ctl.size == hold.size and set(ctl) <= set(rest) and not set(rest) & set(hold)
    c, _ = train_test_split(rest, train_size=hold.size, stratify=y[rest], random_state=9901)
    assert np.array_equal(ctl, np.sort(c))


def test_holdout_folds_stay_inside_the_eighty_percent():
    X, y = _toy((25, 14, 5))
    fits = {}
    for method in ("srbpso_ipx", "srbpso_ipx_ctl"):
        fit, ctx, _ = _engine_inputs(method, _cfg(), X, y)
        rest, hold = holdout_split(y, ctx.seed, 0.2)
        used = np.unique(np.concatenate([np.concatenate(p) for p in ctx.inner]))
        assert np.array_equal(used, rest)
        assert len(ctx.inner) == min(5, np.bincount(y[rest]).min()) == 4
        assert np.isin(ctx.prior_idx, hold).all() == (method == "srbpso_ipx")
        fits[method] = fit
    m = np.arange(X.shape[1]) < 7                                    # both arms share one fitness
    assert fits["srbpso_ipx"].evaluate(m) == fits["srbpso_ipx_ctl"].evaluate(m)


def test_prior_survives_a_class_missing_from_the_holdout():
    X, y = _toy((25, 14, 9))
    keep = y != 1
    W = relieff(X[keep], y[keep], 3, 10)
    assert np.isfinite(W).all() and np.argmax(W) == 0


# ---- Section 8: Study 4 arms --------------------------------------------------------------------
def test_study4_arms_repair_and_cap():
    X, y = _toy(N=200)
    for base in ("srbpso_ipk", "srbpso_v3a", "srbpso_v3b"):
        for K in (10, 20):
            for suffix in ("", "_V4", "_rt", "_V5", "_soft"):
                name = f"{base}_K{K}u{suffix}"
                rec = _fold(name, _cfg(P=10, T=12, Delta=2), (X, y))
                eff = get(name).effective_config(_cfg())
                assert eff["srbpso"]["K_max"] == K and eff["srbpso"]["init_p"] == 0.5
                assert eff["srbpso"]["flip_bias"] == 0.5
                assert eff["srbpso"]["prior_scope"] == get(base).srbpso["prior_scope"]
                if suffix == "_soft":
                    assert rec["extra"]["repair_acted"] == 0, name
                else:
                    assert rec["n_selected"] <= K and rec["extra"]["repair_acted"] >= 10, name
                assert suffix != "_V5" or rec["extra"]["mutations"] == 0, name


def test_initial_masks_are_half_of_the_search_space():
    X, y = _toy(N=700)
    for method, dim in (("srbpso_v3a_K20u_soft", 700), ("srbpso_v3b_K20u_soft", 500), ("srbpso_ipk_K20u_soft", 700)):
        fit, ctx, eff = _engine_inputs(method, _cfg(P=30, T=1), X, y)
        res = sr_bpso(fit, ctx, np.random.default_rng(0), eff, **get(method).kwargs)
        assert abs(res.mean_size_curve[0] / dim - 0.5) < 0.03, method


def test_random_truncation():
    phi = np.linspace(1, 0.01, 50)
    R = RandomTruncationRepair(None, phi, 10)
    s = np.arange(50) < 40
    outs = [R(s, np.random.default_rng(i)) for i in range(400)]
    assert all(o.sum() == 10 and not (o & ~s).any() for o in outs) and s.sum() == 40
    freq = np.mean(outs, axis=0)[:40]
    assert abs(freq - 0.25).max() < 0.1                              # uniform, phi plays no part
    small = np.arange(50) < 10
    assert np.array_equal(R(small, np.random.default_rng(0)), small)
    assert R(np.zeros(50, bool), np.random.default_rng(0)).sum() == 1
    X, y = _toy()
    fit, ctx, eff = _engine_inputs("srbpso_ip", _cfg(repair="random"), X, y)
    assert _raises(ValueError, sr_bpso, fit, ctx, np.random.default_rng(0), eff)        # typo -> error


def test_soft_panel_is_never_cut():
    """Section 8 (d): neither the repair nor the consensus rule may cut the soft-penalty panel to K."""
    X, y = _toy()
    for method in ("srbpso_v3a_K10u_soft", "srbpso_ipk_K10u_soft"):
        caps, real = [], engine.consensus
        engine.consensus = lambda p, n, phi, cap: caps.append(cap) or real(p, n, phi, cap)
        try:
            fit, ctx, eff = _engine_inputs(method, _cfg(T=1), X, y)
            res = sr_bpso(fit, ctx, np.random.default_rng(0), eff, **get(method).kwargs)
        finally:
            engine.consensus = real
        assert caps == [None] and res.mask.sum() > 10, method


# ---- Section 1: logged values; selectors; leakage ------------------------------------------------
def test_inner_bal_error():
    X, y = _toy()
    for method in ("srbpso", "random_search", "srbpso_ipk", "srbpso_v3a", "random_search_v3", "srbpso_ipx"):
        rec = _fold(method, data=(X, y))
        tr = _split(y, 99)[0]
        Xt, yt, g = X[tr], y[tr], rec["selected"]
        folds = inner_splits(yt, 99, 5)
        if method == "srbpso_ipx":
            rest, _ = holdout_split(yt, 9901, 0.2)
            folds = [(rest[a], rest[b]) for a, b in inner_splits(yt[rest], 99, 5)]
        expected = np.mean([1 - balanced_accuracy(yt[b], knn_predict(Xt[a][:, g], yt[a], Xt[b][:, g], 3), 3)
                            for a, b in folds])
        assert abs(rec["inner_bal_error"] - expected) < 1e-12, method
        assert rec["inner_bal_error_folds"] == ("holdout_80pct" if method == "srbpso_ipx" else "repeat_1")
        if not method.endswith(("v3a", "_v3")):
            assert rec["inner_bal_error"] == rec["inner_cv_error"], method


def test_selectors_get_repeat_one_only():
    X, y = _toy()
    a = _fold("mrmr", load_config(), (X, y), q=3)
    b = _fold("mrmr", load_config(V3_CONFIG), (X, y), q=3)
    a.pop("time_s"), b.pop("time_s")
    assert a == b and a["K_in"] == 5


def test_v3_baselines_use_the_v3_objective_and_return_their_best_panel():
    X, y = _toy(N=600)
    for method in ("random_search_v3", "f500_bpso_v3", "sahu2026_v3"):
        rec = _fold(method, data=(X, y))
        E, F, n = rec["inner_cv_error"], rec["fitness"], rec["n_selected"]
        assert abs(F - (0.9 * E + 0.1 * n / 50)) < 1e-12 and F == rec["curve"][-1] or abs(F - rec["curve"][-1]) < 1e-6
        assert "consensus_fallback" not in rec["extra"]


def test_outer_test_fold_never_influences_the_search():
    X, y = _toy()
    te = _split(y, 99)[1]
    X2 = X.copy()
    X2[te] = np.random.default_rng(5).normal(50, 10, X2[te].shape)
    for method in ("srbpso_v3a", "srbpso_v3b", "srbpso_ipk", "srbpso_ip", "srbpso_ipx", "srbpso_ipx_ctl",
                   "srbpso_ipk_K10u_rt", "sahu2026_v3"):
        a, b = _fold(method, data=(X, y)), _fold(method, data=(X2, y))
        assert a["selected"] == b["selected"] and a["fitness"] == b["fitness"], method


def test_gene_filter_is_fitted_on_the_training_part_and_indices_are_restored():
    """Section 5: every method gets the filtered matrix; the log indexes all genes."""
    X, y = _toy(N=80)
    X = np.concatenate([np.zeros((y.size, 30)), X], axis=1)          # 30 genes the filter removes
    ds, seen = _DS(X, y), []
    ds.low_expression_filter = True
    real = runner.fold_genes
    runner.fold_genes = lambda d, tr: seen.append(tr) or np.flatnonzero((d.X[tr] != 0).any(axis=0))
    try:
        tr, te = _split(y, 99)
        for method in ("srbpso_ipk", "srbpso_v3b", "mrmr"):
            rec = run_fold(method, ds, tr, te, 99, 1, _cfg())
            assert rec["n_genes_fold"] == 80 and min(rec["selected"]) >= 30 and 30 in rec["selected"], method
            pred = knn_predict(X[tr][:, rec["selected"]], y[tr], X[te][:, rec["selected"]], 3)
            assert rec["y_pred"] == pred.tolist(), method
            assert all(j >= 30 for g in rec.get("extra", {}).get("sub_gbests", []) for j in g)
    finally:
        runner.fold_genes = real
    assert all(np.array_equal(t, tr) for t in seen) and len(seen) == 3


# ---- Section 4: configuration and registry ------------------------------------------------------
def test_v3_config_keeps_every_global_v2_value():
    a, b = load_config(), load_config(V3_CONFIG)
    free = {"campaign", "log_subdir", "table_subdir", "figure_subdir", "datasets", "_comment"}
    assert {k: v for k, v in a.items() if k not in free} == {k: v for k, v in b.items() if k not in free}
    assert (b["campaign"], b["log_subdir"], b["table_subdir"], b["figure_subdir"]) == \
        ("v3", "logs_v3", "tables_v3", "figures_v3")
    assert b["datasets"] == [*V2_DATASETS, "TOX_171", "SMK_CAN_187", "Carcinom", *RNASEQ]


def test_overrides_are_exactly_those_of_the_table():
    cfg = load_config(V3_CONFIG)
    before = copy.deepcopy(cfg)
    fit = {"alpha": 0.9, "loss": "brier", "size_norm": "K_max"}
    v3a = {"final": "consensus", "prior_scope": "inner_folds"}
    table = {
        "srbpso_v3a": (fit, v3a, {"K_in_repeats": 3}),
        "srbpso_v3b": (fit, {**v3a, "search_pool": {"by": "relieff_inner", "M": 500}}, {"K_in_repeats": 3}),
        **{m: (fit, {}, {"K_in_repeats": 3}) for m in ("random_search_v3", "f500_bpso_v3", "sahu2026_v3")},
        "srbpso_ipk": ({}, {"prior_scope": "per_fold_swarms"}, {}),
        "srbpso_ip": ({}, {"prior_scope": "inner_folds"}, {}),
        "srbpso_ipx": ({}, {"prior_scope": "holdout", "prior_holdout_frac": 0.2}, {}),
        "srbpso_ipx_ctl": ({}, {"prior_scope": "holdout_ctl", "prior_holdout_frac": 0.2}, {}),
        "srbpso": ({}, {}, {}),
    }
    for name, (f, s, c) in table.items():
        eff = get(name).effective_config(cfg)
        assert eff == {**before, "fitness": {**before["fitness"], **f}, "srbpso": {**before["srbpso"], **s},
                       "cv": {**before["cv"], **c}}, name
    assert cfg == before                                             # the file configuration is not modified


def test_groups_of_the_registry():
    main = [m for m, s in METHODS.items() if s.group == "main"]
    assert main == ["srbpso", "lasso", "random_search", "bpso", "bgwo", "f500_bpso", "elastic_net", "mrmr", "sahu2026"]
    v2 = {p.name for p in (ROOT / "results" / "logs_v2" / "colon").iterdir()}
    assert {m for m, s in METHODS.items() if s.group != "exp"} == v2 and len(v2) == 18
    assert set(runner.select_methods(["all"], "colon", load_config())) == v2


def test_campaign_groups():
    v3 = load_config(V3_CONFIG)
    assert campaign_methods("pilot", "colon") == ["srbpso_v3a", "srbpso_v3b", "mrmr"]
    saved = dict(METHODS)
    try:
        METHODS.pop("en_nsga2", None)
        assert "en_nsga2" in campaign_methods("always", "colon")             # never dropped silently
        for name, kind, label in PLUGINS:                                    # stand-ins for missing modules
            METHODS.setdefault(name, Method(name, kind, "missing:missing", label, group="exp", has_settings=True))
        _check_campaign_groups(v3)
    finally:
        METHODS.clear()
        METHODS.update(saved)


def _check_campaign_groups(v3):
    always, new = set(campaign_methods("always", "colon")), set(campaign_methods("always", "TOX_171"))
    assert len(always) == 9 and new - always == {"srbpso", "random_search", "f500_bpso", "mrmr", "sahu2026", "lasso"}
    for word, ref in (("GO-A", "srbpso_v3a"), ("go_b", "srbpso_v3b"), ("NO-GO", "srbpso_ipk")):
        got = runner.select_methods([word], "colon", v3)
        assert len(got) == len(set(got)) == (23 if ref != "srbpso_ipk" else 19) and ref in got
        assert always <= set(got) and sum(m.startswith(f"{ref}_K") for m in got) == 10
        assert not any("_K" in m for m in runner.select_methods([word], "TCGA_STAD", v3))
        other = {"srbpso_v3a", "srbpso_v3b"} - {ref}
        assert not any(m.startswith(o) for m in got for o in other)


def test_plugin_modules_get_their_settings_and_fold_errors():
    """The interface written at the top of experiments/methods.py, with one module of each kind."""
    def fake_nsga(fitness, ctx, rng, cfg):
        assert cfg["fake"] == {"pop": 3} and ctx.dataset == "toy" and len(ctx.inner) == 5
        mask = np.arange(ctx.X_tr.shape[1]) < 2
        errors = fitness.fold_errors(mask)
        assert errors.shape == (5,) and fitness.n_evals == 0
        return OptResult(mask=mask, fitness=1.0, error=float(errors.mean()), curve=[1.0], size_curve=[2], n_evals=7)

    def fake_selector(X_tr, y_tr, X_te, y_te, inner, n_classes, seed, cfg):
        assert cfg["fake"] == {"pop": 3} and len(inner) == 5 and seed == 9901
        return {"selected": [0], "n_selected": 1, "test_acc": 0.0, "test_bacc": 0.0}
    module = types.ModuleType("fake_plugin")
    module.SETTINGS, module.nsga, module.selector = {"pop": 3}, fake_nsga, fake_selector
    sys.modules["fake_plugin"] = module
    try:
        for kind, func in (("metaheuristic", "nsga"), ("selector", "selector")):
            METHODS["fake"] = Method("fake", kind, f"fake_plugin:{func}", "Fake", group="exp", has_settings=True)
            rec = _fold("fake")
            assert rec["selected"] == ([0, 1] if kind == "metaheuristic" else [0]) and "prior_scope" not in rec
            assert rec.get("n_evals", 7) == 7
    finally:
        METHODS.pop("fake", None)
        sys.modules.pop("fake_plugin")


# ---- runner ------------------------------------------------------------------------------------
def test_new_methods_and_frozen_folders_are_guarded():
    assert _raises(SystemExit, runner.main, ["--methods", "srbpso_v3a", "--datasets", "colon", "--runs", "99",
                                             "--log-dir", tempfile.gettempdir()])            # v2 configuration
    assert _raises(SystemExit, runner.main, ["--methods", "srbpso", "--datasets", "colon", "--runs", "31"])
    assert _raises(SystemExit, runner.main, ["--config", str(V3_CONFIG), "--datasets", "colon", "--runs", "99"])
    for key, preset in CAMPAIGN_GROUPS.items():
        assert load_config(ROOT / preset["config"])["campaign"] == ("v2" if key == "pilot_v2ref" else "v3")


def _with_fake_dataset(fn):
    real = runner._dataset, runner.load_dataset
    X, y = _toy(N=60)
    ds = _DS(X, y)
    ds.sha256 = "0" * 64
    runner._dataset = runner.load_dataset = lambda name: ds
    try:
        with tempfile.TemporaryDirectory() as tmp:
            fn(Path(tmp))
    finally:
        runner._dataset, runner.load_dataset = real


def test_run_resume_and_effective_config():
    def body(tmp):
        cfg_path = tmp / "cfg.json"
        cfg_path.write_text(json.dumps(_cfg()))
        args = ["--config", str(cfg_path), "--methods", "srbpso_ipk", "srbpso_v3a", "--datasets", "colon", "--runs",
                "99", "--jobs", "1", "--log-dir", str(tmp / "logs")]
        assert runner.main(args) == 0
        path = runner.log_path("colon", "srbpso_v3a", 99, tmp / "logs")
        log = json.loads(path.read_text())
        assert log["effective_config"] == get("srbpso_v3a").effective_config(_cfg()) and log["config"] == _cfg()
        assert log["group"] == "exp" and all(r["prior_scope"] == "inner_folds" for r in log["folds"])
        assert not list((tmp / "logs").rglob("*.tmp"))
        before = path.read_bytes()
        other = runner.log_path("colon", "srbpso_ipk", 99, tmp / "logs")
        other.write_text(other.read_text()[:500])                    # damaged, as after a power cut
        assert runner.main(args) == 0
        assert path.read_bytes() == before and json.loads(other.read_text())["run"] == 99
    _with_fake_dataset(body)


def test_a_killed_write_leaves_no_partial_log():
    with tempfile.TemporaryDirectory() as tmp:
        out, real = Path(tmp) / "a" / "run_99.json", runner.os.replace

        def killed(*_):
            raise KeyboardInterrupt
        runner.os.replace = killed
        try:
            assert _raises(KeyboardInterrupt, runner.write_atomic, out, "{}")
        finally:
            runner.os.replace = real
        assert not out.exists() and runner.read_finished(out) is None
        runner.write_atomic(out, '{"folds":[1]}')
        assert runner.read_finished(out) == {"folds": [1]}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
