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

Campaign v3 (PREREGISTRATION_v3.md), selected through per-method overrides of ``cfg["srbpso"]``; an
absent key keeps the v2 behaviour:
    prior_scope  "outer_train" (v2) | "inner_folds" | "holdout" | "holdout_ctl" | "per_fold_swarms":
                 the samples the prior phi is computed on, see ``_priors`` and ``_per_fold_search``
    final        "gbest" (v2) | "consensus": the genes that at least half of the personal bests share
    search_pool  null (v2) | {"by": "relieff_inner", "M": 500}: the swarm only searches the M genes with
                 the highest phi
    init_p       null (v2) | inclusion probability of every gene in the initial masks
    repair       also "random_truncation" (control arm of Study 4)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from common.fitness import WrapperFitness
from common.knn import zscore_stats
from common.optim import OptResult
from srbpso.relevance import anova_f, relevance, seeding_probabilities
from srbpso.relief import relieff
from srbpso.repair import MRMRRepair, RandomTruncationRepair, SparsityRepair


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


# ---- prior, search pool and consensus ------------------------------------------------------------
def _priors(ctx, sp: dict) -> tuple[list[np.ndarray], str]:
    """Relevance vectors phi of the configured prior scope, and the scope that was really used.

    One vector per inner fold for "inner_folds" and "per_fold_swarms", otherwise a single vector.
    A scope whose samples are missing from ``ctx`` is an error; there is no fallback to another scope.
    """
    scope = sp.get("prior_scope", "outer_train")
    if scope == "outer_train":
        parts = [slice(None)]
    elif scope in ("inner_folds", "per_fold_swarms"):
        inner = getattr(ctx, "inner", None)
        if not inner:
            raise ValueError(f"prior_scope {scope!r} needs the inner folds")
        parts = [tr for tr, _ in inner]
    elif scope in ("holdout", "holdout_ctl"):
        if getattr(ctx, "prior_idx", None) is None:
            raise ValueError(f"prior_scope {scope!r} needs the samples of the prior")
        parts = [ctx.prior_idx]
    else:
        raise ValueError(f"unknown prior_scope {scope!r}")

    def scores(X, y):
        if sp.get("prior", "anova") == "relieff":
            return relieff(X, y, ctx.n_classes, sp.get("relieff_k", 10))
        return anova_f(X, y, ctx.n_classes)
    return [relevance(scores(ctx.X_tr[i], ctx.y_tr[i]), sp["eps_phi"]) for i in parts], scope


def _search_pool(phi: np.ndarray, M: int) -> np.ndarray:
    """The M genes with the highest phi (ties: smaller index), in increasing index order."""
    return np.sort(np.lexsort((np.arange(phi.size), -phi))[:M])


def consensus(panels: np.ndarray, min_count: int, phi: np.ndarray, cap: int | None) -> np.ndarray | None:
    """Genes that occur in at least ``min_count`` rows of ``panels``; None if there is no such gene.

    If more than ``cap`` genes remain, ``cap`` of them are kept, ordered by higher count, then higher
    phi, then smaller index. ``cap=None`` never cuts (soft-penalty arm of Study 4).
    """
    count = panels.sum(axis=0)
    genes = np.flatnonzero(count >= min_count)
    if genes.size == 0:
        return None
    if cap is not None:
        genes = genes[np.lexsort((genes, -phi[genes], -count[genes]))[:cap]]
    mask = np.zeros(phi.size, dtype=bool)
    mask[genes] = True
    return mask


def _best_sub_swarm(errors, sizes) -> int:
    """Sub-swarm with the lowest own-fold error; ties: smaller panel, then lower fold number."""
    return int(np.lexsort((np.arange(len(errors)), sizes, errors))[0])


def _standardised(X: np.ndarray) -> np.ndarray:
    """Z-scored matrix for the repair correlations; a constant gene gets z = 0, hence rho = 0."""
    mu, sd = zscore_stats(X)
    Z = (X - mu) / sd
    Z[:, X.std(axis=0) == 0] = 0.0
    return Z


def _make_repair(Z: np.ndarray, phi: np.ndarray, sp: dict, repair: bool, redundancy: bool):
    """Repair operator named by ``sp["repair"]``; ``repair=False`` is V3, ``redundancy=False`` V4."""
    kind = sp.get("repair", "threshold")
    if kind == "mrmr":
        return MRMRRepair(Z, phi, sp["K_max"], sp.get("repair_guard", 4), enforce_budget=repair, redundancy=redundancy)
    if kind == "threshold":
        return SparsityRepair(Z, phi, sp["K_max"], sp["tau"], enforce_budget=repair, redundancy=redundancy)
    if kind == "random_truncation" and repair and redundancy:
        return RandomTruncationRepair(Z, phi, sp["K_max"])
    raise ValueError(f"unknown or incompatible repair {kind!r}")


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
        The best mask found (gbest, or the consensus panel if configured) with its F and E_CV, the
        per-iteration best-so-far and subset-size curves of the search, the evaluation count, and
        mutation and repair diagnostics.
    """
    sp, P = cfg["srbpso"], cfg["swarm"]["P"]
    flags = dict(seeding=seeding, time_varying=time_varying, repair=repair, redundancy=redundancy,
                 mutation=mutation, biased_flip=biased_flip, hybrid=hybrid)
    final, pool = sp.get("final", "gbest"), sp.get("search_pool")
    if final not in ("gbest", "consensus"):
        raise ValueError(f"unknown final {final!r}")
    # Algorithm 1, lines 1-2: relevance (the inner folds are already fixed inside ``fitness``)
    phis, scope = _priors(ctx, sp)
    cap = sp["K_max"] if repair else None          # without the repair no rule cuts the panel
    if scope == "per_fold_swarms":
        if pool or final != "gbest":
            raise ValueError("per_fold_swarms has its own final panel and no search pool")
        return _per_fold_search(fitness, ctx, rng, cfg, phis, cap, flags)

    phi = phis[0] if len(phis) == 1 else np.mean(phis, axis=0)
    genes, X = None, ctx.X_tr
    if pool:
        if pool["by"] != "relieff_inner" or scope != "inner_folds":
            raise ValueError("search_pool needs by = relieff_inner and prior_scope = inner_folds")
        genes = _search_pool(phi, pool["M"])
        phi, X = phi[genes], X[:, genes]
    sw = _swarm(fitness, phi, _standardised(X), rng, cfg, P, genes, **flags)

    mask, F, E = sw.g, sw.Fg, sw.Eg
    extra = {} if scope == "outer_train" else {"prior_scope": scope, "prior_norms": _norms(phis)}
    if final == "consensus":
        agreed = consensus(sw.Pb, (P + 1) // 2, phi, cap)
        extra.update(consensus_fallback=agreed is None)
        mask = mask if agreed is None else agreed
    if genes is not None:
        extra["search_dim"] = int(genes.size)
        mask = _embed(mask, genes, fitness.N)
    if final == "consensus":
        F, E = fitness.score(mask)                 # describes the returned panel; not an evaluation
    return OptResult(mask=mask, fitness=F, error=E, curve=sw.curve, size_curve=sw.size_curve,
                     mean_size_curve=sw.mean_size, n_evals=fitness.n_evals, extra={**_diagnostics([sw]), **extra})


def _embed(mask: np.ndarray, genes: np.ndarray, N: int) -> np.ndarray:
    """Mask over ``genes`` written into a mask over all N genes."""
    full = np.zeros(N, dtype=bool)
    full[genes[mask]] = True
    return full


def _norms(phis) -> list[float]:
    """Euclidean norm of every prior vector, for the run log."""
    return [float(np.linalg.norm(phi)) for phi in phis]


def _per_fold_search(fitness: WrapperFitness, ctx, rng, cfg: dict, phis, cap: int | None, flags: dict) -> OptResult:
    """One sub-swarm per inner fold (PREREGISTRATION_v3.md, Section 3, ``srbpso_ipk``).

    Sub-swarm j uses the prior, the z-scores and the correlations of the training part of fold j and is
    scored on fold j only. The final panel holds the genes of at least half of the sub-swarm bests; its
    F and E_CV are computed on all inner folds after the search. The logged curves are the means over
    the sub-swarms, each of which minimises F on its own fold.
    """
    K, P = len(ctx.inner), cfg["swarm"]["P"]
    if len(fitness._folds) != K:
        raise ValueError("per_fold_swarms needs exactly one inner split")
    swarms = []
    for j, (tr, _) in enumerate(ctx.inner):
        own = fitness.single_fold(j)
        P_j = P // K + (j < P % K)
        swarms.append(_swarm(own, phis[j], _standardised(ctx.X_tr[tr]), rng, cfg, P_j, **flags))
        fitness.n_evals += own.n_evals
    mask = consensus(np.array([sw.g for sw in swarms]), (K + 1) // 2, np.mean(phis, axis=0), cap)
    fallback = mask is None
    if fallback:
        mask = swarms[_best_sub_swarm([sw.Eg for sw in swarms], [int(sw.g.sum()) for sw in swarms])].g
    F, E = fitness.score(mask)
    extra = {**_diagnostics(swarms), "prior_scope": "per_fold_swarms", "prior_norms": _norms(phis),
             "consensus_fallback": fallback,
             "sub_gbests": [np.flatnonzero(sw.g).tolist() for sw in swarms],
             "sub_errors": [sw.Eg for sw in swarms]}
    mean = lambda key: np.mean([getattr(sw, key) for sw in swarms], axis=0)      # noqa: E731
    return OptResult(mask=mask, fitness=F, error=E, curve=mean("curve").tolist(),
                     size_curve=np.rint(mean("size_curve")).astype(int).tolist(),
                     mean_size_curve=mean("mean_size").tolist(), n_evals=fitness.n_evals, extra=extra)


def _diagnostics(swarms) -> dict:
    """Mutation and repair counters summed over the (sub-)swarms of one search."""
    sizes = [v for sw in swarms for v in sw.pre_sizes]
    return {"mutations": sum(sw.n_mut for sw in swarms), "mutations_accepted": sum(sw.n_mut_acc for sw in swarms),
            "mean_pre_repair_size": float(np.mean(sizes)), "max_pre_repair_size": int(np.max(sizes)),
            **{key: sum(sw.repair_stats[key] for sw in swarms) for key in swarms[0].repair_stats}}


@dataclass
class _SwarmRun:
    """Final state and history of one (sub-)swarm; masks are over the searched genes."""
    g: np.ndarray                  # global best mask
    Fg: float
    Eg: float
    Pb: np.ndarray                 # personal-best masks (P x D)
    curve: list
    size_curve: list
    mean_size: list
    n_mut: int
    n_mut_acc: int
    pre_sizes: list
    repair_stats: dict


def _swarm(fitness: WrapperFitness, phi: np.ndarray, Z: np.ndarray, rng: np.random.Generator, cfg: dict,
           P: int, genes: np.ndarray | None = None, *, seeding: bool, time_varying: bool, repair: bool,
           redundancy: bool, mutation: bool, biased_flip: bool, hybrid: str | None) -> _SwarmRun:
    """Algorithm 1 with ``P`` particles over the genes of ``phi``.

    ``genes`` maps the searched genes to the columns of ``fitness``; ``None`` means all genes.
    The other arguments are those of ``sr_bpso``.
    """
    sw, sp = cfg["swarm"], cfg["srbpso"]
    T = sw["T"]
    w_max, w_min, c1, c2 = sw["w_max"], sw["w_min"], sw["c1"], sw["c2"]
    v_max = sw["v_max"]
    v_end = sw["v_end"] if time_varying else sw["v_max"]                         # V2
    Delta = sp["Delta"] if mutation else np.inf                                  # V5
    N = phi.size
    # Note: the evaluation budget per outer fold is at most P + T*P + floor(T/Delta) = 3,040
    # (30 initial + 3,000 swarm updates + up to 10 mutation attempts); fitness.n_evals counts
    # every call, including cache hits, so the budget is honest.

    def evaluate(mask):
        return fitness.evaluate(mask if genes is None else _embed(mask, genes, fitness.N))

    lam = sp.get("flip_bias")
    use_bias = biased_flip and lam is not None                                   # V6
    if sp.get("init_p") is not None:
        if seeding:
            raise ValueError("init_p needs seeding=False")
        p = np.full(N, float(sp["init_p"]))
    else:
        p = seeding_probabilities(phi, sp["k0"]) if seeding else np.full(N, min(1.0, sp["k0"] / N))  # V1
    R = _make_repair(Z, phi, sp, repair, redundancy)                              # V3, V4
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
        F[i], E[i] = evaluate(S[i])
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
            F[i], E[i] = evaluate(S[i])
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
            f_new, e_new = evaluate(s_new)
            n_mut += 1
            if f_new < Fg:
                g, Fg, Eg = s_new, f_new, e_new
                n_mut_acc += 1
            c = 0
        curve.append(Fg)
        size_curve.append(int(g.sum()))
        mean_size.append(float(S.sum(1).mean()))

    return _SwarmRun(g=g, Fg=Fg, Eg=Eg, Pb=Pb, curve=curve, size_curve=size_curve, mean_size=mean_size,
                     n_mut=n_mut, n_mut_acc=n_mut_acc, pre_sizes=pre_sizes, repair_stats=R.stats())
