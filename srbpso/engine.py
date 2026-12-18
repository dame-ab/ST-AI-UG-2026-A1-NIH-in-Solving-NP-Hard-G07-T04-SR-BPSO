"""SR-BPSO: Sparsity-Repaired Binary Particle Swarm Optimization (paper Section 3, Algorithm 1).

Implemented from scratch in NumPy; no metaheuristic library is used.

Ablation switches (paper Section 4.1, RQ3). Each variant changes exactly one operator and keeps
every other setting and the seeds fixed:
    seeding=False         V1  p_j = k0 / N for every gene (no relevance seeding)
    time_varying=False    V2  v_end = v_max (fixed velocity bound)
    repair=False          V3  only empty masks are repaired (K_max not enforced)
    redundancy=False      V4  Phase A of the repair is skipped (relevance pruning only)
    mutation=False        V5  Delta = infinity (no stagnation mutation)

Phase 2 revision (campaign v2), selected through ``cfg["srbpso"]``; a key that is absent keeps
the v1 behaviour, so v1 logs stay reproducible from the configuration stored in them:
    prior      "anova" (v1) | "relieff": relevance phi from ReliefF on D_tr (srbpso/relief.py)
    flip_bias  null (v1) | lambda in (0, 1]: relevance-biased flips, see ``flip_biased``
    repair     "threshold" (v1, SparsityRepair) | "mrmr" (MRMRRepair, revision guide Eq. 1)
Additional switches of the v2 engine:
    biased_flip=False     V6  plain flips even when flip_bias is set
    hybrid="ga"           H1  + GA uniform crossover of personal bests for the worst particles
    hybrid="ssa"          H2  + Salp Swarm leader-chain update for the worse half of the swarm
"""
from __future__ import annotations

import numpy as np

from common.fitness import WrapperFitness
from common.knn import zscore_stats
from common.optim import OptResult
from srbpso.relevance import anova_f, relevance, seeding_probabilities
from srbpso.relief import relieff
from srbpso.repair import MRMRRepair, SparsityRepair


# ---- update equations (pure functions, checked against the walkthrough of Section 3.4) -------
def inertia(t: int, T: int, w_max: float, w_min: float) -> float:
    """Eq. (7): w(t) = w_max - (w_max - w_min) t / T."""
    return w_max - (w_max - w_min) * t / T


def velocity_bound(t: int, T: int, v_max: float, v_end: float) -> float:
    """Eq. (8): vmax(t) = v_max - (v_max - v_end) t / T."""
    return v_max - (v_max - v_end) * t / T


def velocity_update(v, s, pbest, gbest, w, c1, c2, r1, r2, vbar):
    """Eqs. (7)-(8): inertia + cognitive + social, then clamp to [-vbar, vbar]."""
    s = s.astype(float)
    v_new = w * v + c1 * r1 * (pbest.astype(float) - s) + c2 * r2 * (gbest.astype(float) - s)
    return np.clip(v_new, -vbar, vbar)


def transfer(v):
    """Eq. (9): V-shaped transfer |tanh(v)|.

    Unlike the S-shaped sigmoid of classic BPSO (sigmoid(0) = 0.5, so a motionless particle still
    re-randomises half of its bits), |tanh(0)| = 0: a bit with zero velocity never flips, so a
    sparse mask stays sparse. The velocity bound shrinks from 4 to 1 (Eq. 8), which caps the
    flip probability at tanh(4) = 0.9993 early and tanh(1) = 0.7616 at the end.
    """
    return np.abs(np.tanh(v))


def flip(s, v, u):
    """Eq. (10): flip bit j when u_j < |tanh(v_j)|."""
    return np.logical_xor(s, u < transfer(v))


def flip_biased(s, v, u, phi, lam: float):
    """Relevance-biased flip (Phase 2, revision R1): bit j flips when u_j < |tanh(v_j)| * b_j, with

        b_j = lam + (1 - lam) * phi_j         if s_j = 0 (a relevant gene enters more easily)
        b_j = lam + (1 - lam) * (1 - phi_j)   if s_j = 1 (a relevant gene leaves less easily)

    phi_j in [eps, 1] is the ReliefF relevance of gene j on D_tr. lam = 1 gives the plain flip of
    Eq. (10); lam > 0 keeps every flip possible, so no gene is ever locked in or out.
    """
    b = np.where(s, lam + (1.0 - lam) * (1.0 - phi), lam + (1.0 - lam) * phi)
    return np.logical_xor(s, u < transfer(v) * b)


def _tournament(Fp: np.ndarray, rng: np.random.Generator, size: int = 2) -> int:
    """Index of the best of ``size`` uniformly drawn particles (by personal-best F)."""
    cand = rng.choice(Fp.size, size=size, replace=False)
    return int(cand[np.argmin(Fp[cand])])


# ---- engine ------------------------------------------------------------------------------------
def sr_bpso(fitness: WrapperFitness, ctx, rng: np.random.Generator, cfg: dict, *,
            seeding: bool = True, time_varying: bool = True, repair: bool = True,
            redundancy: bool = True, mutation: bool = True, biased_flip: bool = True,
            hybrid: str | None = None) -> OptResult:
    """Run SR-BPSO (Algorithm 1) on one outer fold.

    Args:
        fitness: wrapper fitness F built on the outer-training part; also counts evaluations.
        ctx: fold context exposing ``X_tr``, ``y_tr`` and ``n_classes`` (outer-training data only).
        rng: random generator seeded with 100 q + f, the only source of randomness.
        cfg: experiment configuration (``swarm`` and ``srbpso`` sections of Table 3).
        seeding, time_varying, repair, redundancy, mutation, biased_flip: ablation switches;
            setting one to False gives variant V1..V6 (see the module docstring).
        hybrid: None, "ga" (H1) or "ssa" (H2); both keep exactly P evaluations per iteration.

    Returns:
        The best mask found (gbest) with its F and E_CV, the per-iteration best-so-far and
        subset-size curves, the evaluation count, and mutation and repair diagnostics.
    """
    sw, sp = cfg["swarm"], cfg["srbpso"]
    P, T = sw["P"], sw["T"]
    w_max, w_min, c1, c2 = sw["w_max"], sw["w_min"], sw["c1"], sw["c2"]
    v_max = sw["v_max"]
    v_end = sw["v_end"] if time_varying else sw["v_max"]                         # V2
    Delta = sp["Delta"] if mutation else np.inf                                  # V5
    N = fitness.N
    # Note: the evaluation budget per outer fold is at most P + T*P + floor(T/Delta) = 3,040
    # (30 initial + 3,000 swarm updates + up to 10 mutation attempts); fitness.n_evals counts
    # every call, including cache hits, so the budget is honest.

    # Algorithm 1, lines 1-2: relevance, seeding probabilities, z-scored D_tr (inner folds are
    # already fixed inside ``fitness``)
    if sp.get("prior", "anova") == "relieff":
        a = relieff(ctx.X_tr, ctx.y_tr, ctx.n_classes, sp.get("relieff_k", 10))
    else:
        a = anova_f(ctx.X_tr, ctx.y_tr, ctx.n_classes)
    phi = relevance(a, sp["eps_phi"])
    lam = sp.get("flip_bias")
    use_bias = biased_flip and lam is not None                                   # V6
    p = seeding_probabilities(phi, sp["k0"]) if seeding else np.full(N, min(1.0, sp["k0"] / N))  # V1
    mu, sd = zscore_stats(ctx.X_tr)
    Z = (ctx.X_tr - mu) / sd
    Z[:, ctx.X_tr.std(axis=0) == 0] = 0.0          # constant gene -> z = 0 -> rho = 0
    if sp.get("repair", "threshold") == "mrmr":
        R = MRMRRepair(Z, phi, sp["K_max"], sp.get("repair_guard", 4),
                       enforce_budget=repair, redundancy=redundancy)              # V3, V4
    else:
        R = SparsityRepair(Z, phi, sp["K_max"], sp["tau"], enforce_budget=repair, redundancy=redundancy)
    if hybrid not in (None, "ga", "ssa"):
        raise ValueError(f"unknown hybrid {hybrid!r}")
    n_ga = max(1, round(sp.get("ga_frac", 0.2) * P)) if hybrid == "ga" else 0

    # lines 3-7: initial swarm
    S = np.zeros((P, N), dtype=bool)
    V = np.zeros((P, N))
    F = np.empty(P)
    E = np.empty(P)
    pre_sizes = []
    for i in range(P):
        s = rng.random(N) < p
        pre_sizes.append(int(s.sum()))
        S[i] = R(s, rng)
        F[i], E[i] = fitness.evaluate(S[i])
    Pb, Fp, Ep = S.copy(), F.copy(), E.copy()

    # line 8: gbest, ties -> smaller ||.||_0, then smaller index
    sizes = Pb.sum(axis=1)
    i_star = int(np.lexsort((np.arange(P), sizes, Fp))[0])
    g, Fg, Eg = Pb[i_star].copy(), float(Fp[i_star]), float(Ep[i_star])
    c = 0                                          # iterations since gbest last improved

    curve, size_curve, mean_size = [Fg], [int(g.sum())], [float(S.sum(1).mean())]
    n_mut, n_mut_acc = 0, 0                        # stagnation mutations tried / accepted
    for t in range(T):                                                            # line 9
        w = inertia(t, T, w_max, w_min)
        vbar = velocity_bound(t, T, v_max, v_end)
        g_t = g.copy()                                                            # synchronous update
        r1 = rng.random((P, N))
        r2 = rng.random((P, N))
        u = rng.random((P, N))
        V = velocity_update(V, S, Pb, g_t[None, :], w, c1, c2, r1, r2, vbar)       # line 14
        S_prev = S
        S = flip_biased(S, V, u, phi, lam) if use_bias else flip(S, V, u)         # line 15
        if hybrid == "ga":
            # H1: the n_ga worst particles (by current F, ties -> larger index) are replaced by a
            # uniform-crossover child of two tournament-selected personal bests
            for i in np.argsort(-F, kind="stable")[:n_ga]:
                p1, p2 = _tournament(Fp, rng), _tournament(Fp, rng)
                S[i] = np.where(rng.random(N) < 0.5, Pb[p1], Pb[p2])
        elif hybrid == "ssa":
            # H2: particles ranked by personal-best F; the better half keeps its PSO move, each
            # particle of the worse half takes every bit from its predecessor in the chain (already
            # updated) or from its own previous position with probability 0.5 (binary midpoint)
            chain = np.lexsort((np.arange(P), Fp))
            for r in range(P // 2, P):
                i, prev = chain[r], chain[r - 1]
                S[i] = np.where(rng.random(N) < 0.5, S[prev], S_prev[i])
        for i in range(P):
            pre_sizes.append(int(S[i].sum()))
            S[i] = R(S[i], rng)                                                   # line 16
            F[i], E[i] = fitness.evaluate(S[i])
            if F[i] < Fp[i]:                                                      # lines 17-19
                Pb[i], Fp[i], Ep[i] = S[i], F[i], E[i]
        i_star = int(np.argmin(Fp))                                               # line 21
        if Fp[i_star] < Fg:                                                       # lines 22-26
            g, Fg, Eg = Pb[i_star].copy(), float(Fp[i_star]), float(Ep[i_star])
            c = 0
        else:
            c += 1
        if c >= Delta:                                                            # lines 27-34, Eq. (11)
            # The m_mut genes are drawn uniformly from all N genes (not relevance-weighted), so a
            # mutation mostly switches on irrelevant genes; in the 30-run logs it is accepted in
            # only 1-7 of ~900 attempts per dataset.
            M = rng.choice(N, size=sp["m_mut"], replace=False)
            s_new = g.copy()
            s_new[M] = ~s_new[M]
            s_new = R(s_new, rng)
            f_new, e_new = fitness.evaluate(s_new)
            n_mut += 1
            if f_new < Fg:
                g, Fg, Eg = s_new, f_new, e_new
                n_mut_acc += 1
            c = 0
        curve.append(Fg)
        size_curve.append(int(g.sum()))
        mean_size.append(float(S.sum(1).mean()))

    extra = {"mutations": n_mut, "mutations_accepted": n_mut_acc,
             "mean_pre_repair_size": float(np.mean(pre_sizes)),
             "max_pre_repair_size": int(np.max(pre_sizes)), **R.stats()}
    return OptResult(mask=g, fitness=Fg, error=Eg, curve=curve, size_curve=size_curve,
                     mean_size_curve=mean_size, n_evals=fitness.n_evals, extra=extra)
