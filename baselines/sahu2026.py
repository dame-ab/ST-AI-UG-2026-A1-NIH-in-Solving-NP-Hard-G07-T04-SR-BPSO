"""SOTA baseline (Phase 2 revision R4): hybrid mRMR + Binary Lion Optimization (mRMR-BLO) of
B. Sahu et al., Scientific Reports 16, 22270 (2026), doi:10.1038/s41598-026-47463-0.
Re-implemented from scratch in NumPy from the paper (PMC13373222); no metaheuristic library.

Taken from the paper
    * mRMR with the MID criterion as a filter, keeping the M top-ranked genes; BLO searches only them
      (paper, "Feature preprocessing using mRMR"; Eqs. 14-15). Filter code: baselines/mrmr.py.
    * Lion Optimization structure (Algorithms 6-7): nomads (%N = 0.2) and P prides; sex rate
      %S = 0.8 in prides, inverted for nomads; hunting by a group of females with an
      opposition-based encircling attack (Eqs. 3-5); the other females move toward a territory point
      chosen by tournament, size max(2, ceil(K_success / 2)) (Eqs. 6-9); resident males roam %R = 0.2
      of the territory; mating with probability %Ma = 0.3, two cubs per mating (Eqs. 12-13, beta ~
      N(0.5, 0.1)), mutation probability 0.2; defence; nomad movement (Eqs. 10-11); immigration
      rate 0.4; population equilibrium (Table 2).
    * S-shaped transfer: bit j = 1 if u_j < 1 / (1 + exp(-x_j)) (abstract: "S-shaped Transfer Function").

Not specified by the paper; our choices (also listed in REVISION_PLAN.md, assumptions A1-A6)
    A1  MI discretisation: three states at mu -/+ sigma/2 on the training part (baselines/mrmr.py).
    A2  M = K_max = 50: the paper leaves M open; this also enforces the common 50-gene cap (D8).
    A3  Fitness, classifier and budget harmonised with every other wrapper, as revision R4 requires
        identical budgets: the shared F (balanced inner 5-fold error of 3-NN, alpha = 0.99; the paper
        uses alpha = 0.9 and 5-NN), 30 lions, and termination at the shared 3,040-evaluation budget
        (the paper gives neither population size nor iteration count).
    A4  P = 4 prides (Table 2 allows 4-12; 24 resident lions make 6 per pride).
    A5  Details the paper delegates to the original LOA (Yazdani and Jolai, J. Comput. Des. Eng. 3(1),
        2016): each female hunts with probability 0.5; hunters form three random groups and the group
        with the best mean fitness attacks from the centre; each resident male mates with probability
        0.5 (at least one); roaming and territory moves use the Eq. 6 step; the angle theta ~ U(-pi/6,
        pi/6); a mutated coordinate is redrawn uniformly; a nomad male that is fitter than the weakest
        resident male of a random pride takes his place; %I of the females of each pride emigrate.
    A6  Continuous positions live in [-4, 4] (the S-shaped transfer saturates beyond that); the
        initial positions are uniform there, so the initial masks are Bernoulli(0.5) as in Algorithm 7.

The best-so-far F is recorded every P evaluations (P = swarm size, the same points as the swarms),
T + 1 points in total, like baselines/random_search.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from baselines.mrmr import mrmr_mid
from common.fitness import WrapperFitness
from common.optim import OptResult, budget

DEFAULTS = {"n_lions": 30, "n_prides": 4, "nomad_frac": 0.2, "sex_rate": 0.8, "roam_frac": 0.2,
            "mating_prob": 0.3, "mutation_prob": 0.2, "immigrate_rate": 0.4, "hunt_prob": 0.5,
            "mate_male_prob": 0.5, "bound": 4.0}


class _BudgetSpent(Exception):
    pass


@dataclass(eq=False)                # lions are compared by identity
class _Lion:
    pos: np.ndarray
    female: bool
    pride: int                     # -1 = nomad
    best_pos: np.ndarray = None
    best_F: float = math.inf
    best_E: float = 1.0
    best_mask: np.ndarray = None
    improved: bool = False


class _Evaluator:
    """Binarises a position, evaluates it on the shared fitness and enforces the budget."""

    def __init__(self, fitness: WrapperFitness, genes: np.ndarray, rng, B: int, P: int, T: int):
        self.fitness, self.genes, self.rng, self.B = fitness, genes, rng, B
        self.N = fitness.N
        self.checkpoints = {P * (t + 1) for t in range(T + 1)}
        self.count = 0
        self.best = (math.inf, 1.0, None)
        self.curve, self.size_curve = [], []

    def __call__(self, lion: _Lion, pos: np.ndarray) -> float:
        if self.count >= self.B:
            raise _BudgetSpent
        mask = self.rng.random(pos.size) < 1.0 / (1.0 + np.exp(-pos))      # S-shaped transfer
        full = np.zeros(self.N, dtype=bool)
        full[self.genes[mask]] = True
        F, E = self.fitness.evaluate(full)
        self.count += 1
        if F < self.best[0]:
            self.best = (F, E, full)
        if self.count in self.checkpoints:
            self.curve.append(self.best[0])
            self.size_curve.append(int(self.best[2].sum()))
        lion.pos = pos
        if F < lion.best_F:
            lion.best_F, lion.best_E, lion.best_pos, lion.best_mask = F, E, pos.copy(), mask
            lion.improved = True
        return F


def _step_toward(x, target, rng):
    """Eq. (6): x + 2 D rand R1 + U(-1, 1) tan(theta) D R2, R1 toward target, R2 perpendicular."""
    d_vec = target - x
    D = float(np.linalg.norm(d_vec))
    if D == 0.0:
        return x.copy()
    R1 = d_vec / D
    R2 = rng.normal(size=x.size)
    R2 -= R2 @ R1 * R1
    nr = np.linalg.norm(R2)
    R2 = R2 / nr if nr > 0 else R2
    theta = rng.uniform(-math.pi / 6, math.pi / 6)
    return x + 2 * D * rng.random() * R1 + rng.uniform(-1, 1) * math.tan(theta) * D * R2


def sahu2026(fitness: WrapperFitness, ctx, rng: np.random.Generator, cfg: dict) -> OptResult:
    """mRMR-BLO on one outer fold; returns the best mask found, embedded into all N genes."""
    sp = {**DEFAULTS, **cfg.get("sahu2026", {})}
    M = cfg["srbpso"]["K_max"]                                               # A2
    genes = np.sort(mrmr_mid(ctx.X_tr, ctx.y_tr, ctx.n_classes, M))
    D, lb, ub = genes.size, -sp["bound"], sp["bound"]
    P_sw, T = cfg["swarm"]["P"], cfg["swarm"]["T"]
    ev = _Evaluator(fitness, genes, rng, budget(cfg), P_sw, T)
    clip = lambda v: np.clip(v, lb, ub)                                      # noqa: E731

    L = sp["n_lions"]
    n_nomad = max(2, round(sp["nomad_frac"] * L))
    n_pr = sp["n_prides"]
    lions: list[_Lion] = []
    perm = rng.permutation(L)
    for r, i in enumerate(perm):
        nomad = r < n_nomad
        female = rng.random() < (1 - sp["sex_rate"] if nomad else sp["sex_rate"])
        lions.append(_Lion(pos=rng.uniform(lb, ub, D), female=female,
                           pride=-1 if nomad else int(r - n_nomad) % n_pr))
    quota_f = {p: sum(1 for x in lions if x.pride == p and x.female) for p in range(n_pr)}
    quota_m = {p: sum(1 for x in lions if x.pride == p and not x.female) for p in range(n_pr)}
    n_nomad_f = sum(1 for x in lions if x.pride == -1 and x.female)
    n_nomad_m = sum(1 for x in lions if x.pride == -1 and not x.female)

    def mate(fem: _Lion, males: list[_Lion]) -> list[_Lion]:
        beta = rng.normal(0.5, 0.1)
        m_mean = np.mean([m.pos for m in males], axis=0)                     # Eqs. (12)-(13)
        cubs = []
        for w in (beta, 1.0 - beta):
            c = w * fem.pos + (1.0 - w) * m_mean
            mut = rng.random(D) < sp["mutation_prob"]
            c = np.where(mut, rng.uniform(lb, ub, D), c)
            cubs.append(clip(c))
        sexes = [True, False] if rng.random() < 0.5 else [False, True]
        out = []
        for c, female in zip(cubs, sexes):
            cub = _Lion(pos=c, female=female, pride=fem.pride)
            ev(cub, c)
            out.append(cub)
        return out

    it = 0
    try:
        for x in lions:
            ev(x, x.pos)
        while True:
            it += 1
            new_lions: list[_Lion] = []
            for p in range(n_pr):
                pride = [x for x in lions if x.pride == p]
                fem = [x for x in pride if x.female]
                mal = [x for x in pride if not x.female]
                k_success = sum(x.improved for x in pride)
                for x in pride:
                    x.improved = False
                # (i) hunting, Eqs. (3)-(5)
                hunters = [x for x in fem if rng.random() < sp["hunt_prob"]]
                if hunters:
                    groups = rng.integers(0, 3, len(hunters))
                    gfit = [np.mean([h.best_F for h, g in zip(hunters, groups) if g == k]) if np.any(groups == k)
                            else math.inf for k in range(3)]
                    centre = int(np.argmin(gfit))
                    prey = np.mean([h.pos for h in hunters], axis=0)
                    for h, g in zip(hunters, groups):
                        old = h.best_F
                        a = h.pos if g == centre else 2 * prey - h.pos             # Eq. (5) / Eq. (4)
                        new = clip(np.minimum(a, prey) + rng.random(D) * np.abs(a - prey))
                        F = ev(h, new)
                        if F < old and math.isfinite(old) and old > 0:          # Eq. (3): prey flees
                            prey = clip(prey + rng.random() * (old - F) / old * (prey - new))
                # (ii) remaining females move toward a tournament-selected territory point, Eqs. (6)-(9)
                t_size = max(2, math.ceil(k_success / 2))
                for f in (x for x in fem if x not in hunters):
                    cand = rng.choice(len(pride), size=min(t_size, len(pride)), replace=False)
                    target = min((pride[c] for c in cand), key=lambda z: z.best_F).best_pos
                    ev(f, clip(_step_toward(f.pos, target, rng)))
                # (iii) roaming of resident males over %R of the territory
                for m in mal:
                    k = max(1, math.ceil(sp["roam_frac"] * len(pride)))
                    for c in rng.choice(len(pride), size=min(k, len(pride)), replace=False):
                        ev(m, clip(_step_toward(m.pos, pride[c].best_pos, rng)))
                # mating
                for f in fem:
                    if mal and rng.random() < sp["mating_prob"]:
                        chosen = [m for m in mal if rng.random() < sp["mate_male_prob"]] or [mal[rng.integers(len(mal))]]
                        new_lions += mate(f, chosen)
            # nomads: movement, Eqs. (10)-(11)
            nomads = [x for x in lions if x.pride == -1]
            if nomads:
                best_nf = min(x.best_F for x in nomads)
                for x in nomads:
                    pr = 0.1 + (0.5 if best_nf <= 0 else min(0.5, (x.best_F - best_nf) / best_nf))
                    keep = rng.random(D) < pr
                    ev(x, np.where(keep, x.pos, rng.uniform(lb, ub, D)))
                nm = [x for x in nomads if not x.female]
                for f in (x for x in nomads if x.female):
                    if nm and rng.random() < sp["mating_prob"]:
                        new_lions += mate(f, [min(nm, key=lambda z: z.best_F)])
            lions += new_lions
            # (iv) defence: excess males of a pride (cubs included) leave, weakest first
            for p in range(n_pr):
                mal = sorted((x for x in lions if x.pride == p and not x.female), key=lambda z: z.best_F)
                for x in mal[quota_m[p]:]:
                    x.pride = -1
            # nomad males attack a random pride
            for x in [z for z in lions if z.pride == -1 and not z.female]:
                p = int(rng.integers(n_pr))
                res = [z for z in lions if z.pride == p and not z.female]
                if res:
                    weakest = max(res, key=lambda z: z.best_F)
                    if x.best_F < weakest.best_F:
                        x.pride, weakest.pride = p, -1
            # migration: %I of each pride's females become nomads
            for p in range(n_pr):
                fem = [x for x in lions if x.pride == p and x.female]
                for i in rng.choice(len(fem), size=min(len(fem), round(sp["immigrate_rate"] * quota_f[p])),
                                    replace=False):
                    fem[i].pride = -1
            # equilibrium: best nomad females refill the prides; worst surplus lions are removed
            nf = sorted((x for x in lions if x.pride == -1 and x.female), key=lambda z: z.best_F)
            for p in range(n_pr):
                fem = [x for x in lions if x.pride == p and x.female]
                while len(fem) < quota_f[p] and nf:
                    x = nf.pop(0)
                    x.pride = p
                    fem.append(x)
                for x in sorted(fem, key=lambda z: z.best_F)[quota_f[p]:]:
                    x.pride = -1
            keep = [x for x in lions if x.pride >= 0]
            for female, quota in ((True, n_nomad_f), (False, n_nomad_m)):
                pool = sorted((x for x in lions if x.pride == -1 and x.female == female), key=lambda z: z.best_F)
                keep += pool[:quota]
            lions = keep
    except _BudgetSpent:
        pass

    F, E, mask = ev.best
    while len(ev.curve) < T + 1:                                             # budget not reached
        ev.curve.append(F)
        ev.size_curve.append(int(mask.sum()))
    return OptResult(mask=mask, fitness=F, error=E, curve=ev.curve[: T + 1], size_curve=ev.size_curve[: T + 1],
                     n_evals=fitness.n_evals, extra={"mrmr_genes": int(D), "iterations": it})
