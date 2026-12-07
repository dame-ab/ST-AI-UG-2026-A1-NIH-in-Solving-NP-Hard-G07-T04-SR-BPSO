"""B4 - binary grey wolf optimiser (paper Section 4.1).

Standard GWO position update (Mirjalili et al., 2014) with sigmoid binarisation (Emary et al.,
2016, bGWO2): for each leader L in {alpha, beta, delta}
    A = 2 a r1 - a,  C = 2 r2,  D_L = |C * x_L - x|,  X_L = x_L - A * D_L
x_new_j = 1 if u_j < sigmoid(10 * ((X_alpha + X_beta + X_delta)/3 - 0.5)) else 0,
with a decreasing linearly from 2 to 0 over T iterations. Leaders are the three best masks found
so far. Same uniform Bernoulli(0.5) initialisation and penalty-only sparsity as B3.
Budget P + T*P = 3,030 evaluations.
"""
from __future__ import annotations

import numpy as np

from common.fitness import WrapperFitness
from common.optim import OptResult


def bgwo(fitness: WrapperFitness, ctx, rng: np.random.Generator, cfg: dict) -> OptResult:
    """Binary grey wolf optimiser (B4) on all N genes; returns the alpha wolf as the best mask."""
    sw = cfg["swarm"]
    P, T = sw["P"], sw["T"]
    N = fitness.N

    X = rng.random((P, N)) < 0.5
    F = np.empty(P)
    E = np.empty(P)
    for i in range(P):
        F[i], E[i] = fitness.evaluate(X[i])

    # leaders: best three distinct entries seen so far (ties -> smaller size, then earlier)
    order = np.lexsort((np.arange(P), X.sum(1), F))
    leaders = [(float(F[i]), float(E[i]), X[i].copy()) for i in order[:3]]

    def update_leaders(f, e, x):
        """Insert (f, e, x) into the sorted top-3 if it beats a leader and is not already one."""
        nonlocal leaders
        for k, (lf, _, lx) in enumerate(leaders):
            if f < lf:
                if any(np.array_equal(x, leader[2]) for leader in leaders):
                    return
                leaders = leaders[:k] + [(f, e, x.copy())] + leaders[k:2]   # keep exactly 3
                return

    curve = [leaders[0][0]]
    size_curve = [int(leaders[0][2].sum())]
    mean_size = [float(X.sum(1).mean())]
    for t in range(T):
        a = 2.0 - 2.0 * t / T
        lead = [leader[2].astype(float) for leader in leaders]
        Xf = X.astype(float)
        acc = np.zeros((P, N))
        for xl in lead:
            A = 2.0 * a * rng.random((P, N)) - a
            C = 2.0 * rng.random((P, N))
            acc += xl[None, :] - A * np.abs(C * xl[None, :] - Xf)
        prob = 1.0 / (1.0 + np.exp(-10.0 * (acc / 3.0 - 0.5)))
        X = rng.random((P, N)) < prob
        for i in range(P):
            F[i], E[i] = fitness.evaluate(X[i])
            update_leaders(F[i], E[i], X[i])
        curve.append(leaders[0][0])
        size_curve.append(int(leaders[0][2].sum()))
        mean_size.append(float(X.sum(1).mean()))

    best_f, best_e, best_x = leaders[0]
    return OptResult(mask=best_x, fitness=best_f, error=best_e, curve=curve, size_curve=size_curve,
                     mean_size_curve=mean_size, n_evals=fitness.n_evals)
