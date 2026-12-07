"""B2 - Random Search (paper Section 4.1).

Each of ``budget`` masks (the maximum SR-BPSO budget, 3,040) draws its size uniformly from
{1, ..., K_max} and its genes uniformly without replacement from all N genes; the mask with the
lowest F is kept (strict improvement keeps the earlier mask on ties).

To be plotted against the swarms, the best-so-far F is recorded after every block of P masks:
one point for the first P masks ("initialisation") and one per later block of P ("iteration"),
T + 1 points in total. The last point also covers the floor(T/Delta) extra masks.
"""
from __future__ import annotations

import numpy as np

from common.fitness import WrapperFitness
from common.optim import OptResult, budget


def random_search(fitness: WrapperFitness, ctx, rng: np.random.Generator, cfg: dict) -> OptResult:
    """Random Search (B2) with the same evaluation budget as SR-BPSO; returns the best mask drawn."""
    N = fitness.N
    P, T = cfg["swarm"]["P"], cfg["swarm"]["T"]
    K_max = cfg["srbpso"]["K_max"]
    B = budget(cfg)

    best_mask, best_f, best_e = None, np.inf, 1.0
    curve, size_curve = [], []
    # same evaluation counts as a swarm: P (init), 2P, ..., (T+1)P
    checkpoints = {P * (t + 1) for t in range(T + 1)}
    for e in range(1, B + 1):
        size = int(rng.integers(1, min(K_max, N) + 1))
        idx = rng.choice(N, size=size, replace=False)
        mask = np.zeros(N, dtype=bool)
        mask[idx] = True
        f, err = fitness.evaluate(mask)
        if f < best_f:
            best_mask, best_f, best_e = mask, f, err
        if e in checkpoints:
            curve.append(best_f)
            size_curve.append(int(best_mask.sum()))
    # fold the trailing floor(T/Delta) extra masks into the last point
    curve[-1] = best_f
    size_curve[-1] = int(best_mask.sum())
    return OptResult(mask=best_mask, fitness=best_f, error=best_e, curve=curve,
                     size_curve=size_curve, n_evals=fitness.n_evals)
