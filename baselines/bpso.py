"""B3 - standard binary PSO (Kennedy & Eberhart) and B5 - F-500 + BPSO (paper Section 4.1).

B3: S-shaped transfer, s_ij = 1 if u_ij < 1 / (1 + exp(-v_ij)); uniform initialisation
s_ij ~ Bernoulli(0.5); v = 0; the same w(t), c1, c2 as SR-BPSO and a fixed bound v_max = 4.
No seeding, repair or mutation: sparsity enters only through the penalty term of Eq. (3)
(an empty mask gets E_CV = 1). Budget P + T*P = 3,030 evaluations.

B5: the 500 genes with the highest ANOVA F on D_tr (Eq. 5; ties by smaller index) are kept and B3
searches only this truncated set. Masks are embedded back into all N genes before evaluation, so
F (including its ||s||_0 / N term) is the same function every method minimises.
"""
from __future__ import annotations

import numpy as np

from common.fitness import WrapperFitness
from common.optim import OptResult
from srbpso.engine import inertia
from srbpso.relevance import anova_f, rank_genes


def _sigmoid(v):
    """S-shaped transfer function 1 / (1 + exp(-v))."""
    return 1.0 / (1.0 + np.exp(-v))


def bpso(fitness: WrapperFitness, ctx, rng: np.random.Generator, cfg: dict,
         genes: np.ndarray | None = None) -> OptResult:
    """Standard binary PSO (B3), optionally restricted to a subset of genes.

    Args:
        fitness: shared wrapper fitness F over all N genes.
        ctx: fold context (unused by B3; kept for the common metaheuristic signature).
        rng: random generator seeded with 100 q + f.
        cfg: experiment configuration (``swarm`` section).
        genes: indices the swarm may search; ``None`` means all N genes (B3), a top-ANOVA
            subset gives B5.

    Returns:
        gbest embedded back into a length-N mask, with its curves and ``search_dim`` in ``extra``.
    """
    sw = cfg["swarm"]
    P, T = sw["P"], sw["T"]
    N = fitness.N
    genes = np.arange(N) if genes is None else np.asarray(genes)
    D = genes.size

    def evaluate(x):
        # embed the D-dimensional particle into all N genes so F is comparable across methods
        full = np.zeros(N, dtype=bool)
        full[genes[x]] = True
        return fitness.evaluate(full)

    S = rng.random((P, D)) < 0.5
    V = np.zeros((P, D))
    F = np.empty(P)
    E = np.empty(P)
    for i in range(P):
        F[i], E[i] = evaluate(S[i])
    Pb, Fp, Ep = S.copy(), F.copy(), E.copy()
    i_star = int(np.lexsort((np.arange(P), Pb.sum(1), Fp))[0])
    g, Fg, Eg = Pb[i_star].copy(), float(Fp[i_star]), float(Ep[i_star])

    curve, size_curve, mean_size = [Fg], [int(g.sum())], [float(S.sum(1).mean())]
    for t in range(T):
        w = inertia(t, T, sw["w_max"], sw["w_min"])
        g_t = g.astype(float)
        r1, r2, u = rng.random((P, D)), rng.random((P, D)), rng.random((P, D))
        Sf = S.astype(float)
        V = w * V + sw["c1"] * r1 * (Pb - Sf) + sw["c2"] * r2 * (g_t[None, :] - Sf)
        V = np.clip(V, -sw["v_max"], sw["v_max"])
        S = u < _sigmoid(V)
        for i in range(P):
            F[i], E[i] = evaluate(S[i])
            if F[i] < Fp[i]:
                Pb[i], Fp[i], Ep[i] = S[i], F[i], E[i]
        i_star = int(np.argmin(Fp))
        if Fp[i_star] < Fg:
            g, Fg, Eg = Pb[i_star].copy(), float(Fp[i_star]), float(Ep[i_star])
        curve.append(Fg)
        size_curve.append(int(g.sum()))
        mean_size.append(float(S.sum(1).mean()))

    mask = np.zeros(N, dtype=bool)
    mask[genes[g]] = True
    return OptResult(mask=mask, fitness=Fg, error=Eg, curve=curve, size_curve=size_curve,
                     mean_size_curve=mean_size, n_evals=fitness.n_evals, extra={"search_dim": int(D)})


def f500_bpso(fitness: WrapperFitness, ctx, rng: np.random.Generator, cfg: dict) -> OptResult:
    """B5: BPSO on the ``filter_top`` (500) genes with the highest ANOVA F on D_tr."""
    a = anova_f(ctx.X_tr, ctx.y_tr, ctx.n_classes)
    top = np.sort(rank_genes(a)[: cfg["baselines"]["filter_top"]])
    return bpso(fitness, ctx, rng, cfg, genes=top)
