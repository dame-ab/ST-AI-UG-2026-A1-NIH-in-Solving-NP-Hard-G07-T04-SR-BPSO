"""EN-NSGA-II: Elastic Net-guided NSGA-II (Study 5; PREREGISTRATION_v3.md, Section 10, C24).

Re-implementation of Subhani, Murali and Sanaboina, Discover Computing 29, 528 (2026), from the module
files of https://github.com/subhani6868/ElasticNet-NSGAII-FS, commit
d608c92d43ca6b199bc1562a469f9905b2ba00ce. Portions follow that code closely; its licence is below.

1. Prior w: absolute Elastic Net weights on z-scored D_tr (label 0/1; one-vs-rest sum if C > 2).
2. Search: NSGA-II on f1 = mean and f3 = standard deviation (divisor K_in - 1) of the balanced 3-NN
   error over the inner folds of repeat 1, and f2 = |s| / N. 60 + 49 * 60 = 3,000 evaluations. The first
   population and the bit-flip mutation are guided by w.
3. One panel of the final non-dominated set: the lowest weighted sum of the scaled objectives among the
   10 panels with the highest knee score.

The pre-registered changes to the released code are the classifier and folds, the one-vs-rest prior, the
factor 20 in the initial probability, the mutation probability (1 - w_j) / N, the 50-gene limit and the tie
rules of step 3. The specification also sets 49 generations; the released configuration has 80.

Details that the specification leaves open:
* The 50-gene limit is applied once per panel: after initialisation, and to a child after crossover and
  mutation together.
* Objectives, knee scores and weighted sums are rounded to 12 decimals. Values that are equal on paper
  are then equal here, whatever the order of the folds, and the tie rules apply as written.
* If one panel has both the lowest f1 and the lowest f2 there is no line; all knee scores are 0, as in the
  released code, and the tie rule picks the 10 candidates.
* Order inside a front: by the position of the last dominating panel, then by index. The released code
  iterates over a Python set there, whose order is not defined.

What the log fields mean. The search has no scalar fitness, so they describe panels on the scale of the
other wrappers: ``error`` is f1 of the returned panel, ``fitness`` is F = alpha * f1 + (1 - alpha) * |s| / N of
that panel (Eq. 3), and ``curve`` / ``size_curve`` give the lowest F evaluated so far and the size of that
panel. The search never uses F, so ``fitness`` may be above ``curve[-1]``.

Licence of the released code:

MIT License

Copyright (c) 2026 subhani

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

from common.fitness import WrapperFitness
from common.optim import OptResult

DECIMALS = 12
SETTINGS = {
    "en_alpha": 0.01,               # sklearn's alpha (lambda_ in the released configuration)
    "en_l1_ratio": 0.5,
    "en_max_iter": 5000,
    "epsilon": 1e-12,
    "population": 60,
    "generations": 49,              # released: 80
    "crossover_rate": 0.9,
    "gamma": 0.85,                  # share of w in the initial probability; the rest is uniform
    "init_factor": 20.0,            # released: 1
    "mutation_factor": 1.0,         # mutation probability = factor * (1 - w_j) / N; released: 0.10 * (1 - w_j)
    "K_max": 50,                    # released: no limit
    "knee_top_k": 10,
    "omega": [0.5, 0.25, 0.25],
    "round_decimals": DECIMALS,     # logged only; the code reads DECIMALS
}


@dataclass(frozen=True)
class Population:
    """Panels with their objectives, front numbers (0 = best) and crowding distances."""
    S: np.ndarray          # (P, N) bool
    F: np.ndarray          # (P, 3)
    rank: np.ndarray
    crowding: np.ndarray


# ---- step 1: prior ------------------------------------------------------------------------------
def weights_from_coefficients(beta: np.ndarray, epsilon: float) -> np.ndarray:
    """w_j = (|beta_j| + epsilon) / sum; uniform if every coefficient is zero."""
    a = np.abs(np.asarray(beta, dtype=float))
    if a.sum() == 0.0:
        a = np.ones_like(a)
    a = a + epsilon
    return a / a.sum()


def elastic_net_prior(X: np.ndarray, y: np.ndarray, n_classes: int, st: dict) -> tuple[np.ndarray, dict]:
    """Prior w over the genes, and diagnostics of the Elastic Net fits.

    Two classes: one regression on the 0/1 label. More: one per class against the rest, and the absolute
    coefficients are summed.
    """
    Xs = StandardScaler().fit_transform(np.asarray(X, dtype=float))
    total, n_iter, unconverged = np.zeros(X.shape[1]), [], 0
    for c in ([1] if n_classes == 2 else range(n_classes)):
        model = ElasticNet(alpha=st["en_alpha"], l1_ratio=st["en_l1_ratio"], max_iter=st["en_max_iter"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(Xs, (y == c).astype(float))
        unconverged += any(issubclass(w.category, ConvergenceWarning) for w in caught)
        total = total + np.abs(model.coef_)
        n_iter.append(int(model.n_iter_))
    info = {"prior_nonzero": int(np.count_nonzero(total)), "prior_n_iter": n_iter,
            "prior_unconverged_fits": int(unconverged)}
    return weights_from_coefficients(total, st["epsilon"]), info


# ---- step 2: operators --------------------------------------------------------------------------
def fill_empty(s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """An empty panel gets the gene with the highest w (ties: smaller index)."""
    if s.any():
        return s
    out = s.copy()
    out[int(np.argmax(w))] = True
    return out


def cap_panel(s: np.ndarray, w: np.ndarray, K_max: int) -> np.ndarray:
    """A panel above ``K_max`` genes keeps those with the highest w (ties: smaller index)."""
    idx = np.flatnonzero(s)
    if idx.size <= K_max:
        return s
    out = np.zeros_like(s)
    out[idx[np.argsort(-w[idx], kind="stable")[:K_max]]] = True
    return out


def initial_probability(w: np.ndarray, gamma: float, factor: float) -> np.ndarray:
    """min(1, factor * (gamma * w_j + (1 - gamma) / N))."""
    return np.minimum(1.0, factor * (gamma * w + (1.0 - gamma) * (1.0 / w.size)))


def guided_population(P: int, w: np.ndarray, gamma: float, factor: float, rng: np.random.Generator) -> np.ndarray:
    """``P`` random panels drawn with ``initial_probability``; none is empty."""
    S = rng.random((P, w.size)) < initial_probability(w, gamma, factor)
    return np.array([fill_empty(s, w) for s in S])


def one_point_crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Swap the tails behind a cut drawn from 1..N-2, as released; panels of 1 or 2 genes are copied."""
    if a.size <= 2:
        return a.copy(), b.copy()
    cut = int(rng.integers(1, a.size - 1))
    return np.concatenate([a[:cut], b[cut:]]), np.concatenate([b[:cut], a[cut:]])


def guided_mutation(s: np.ndarray, w: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Flip every gene with probability rate * (1 - w_j); the result is never empty."""
    return fill_empty(s ^ (rng.random(s.size) < rate * (1.0 - w)), w)


# ---- step 2: NSGA-II ----------------------------------------------------------------------------
def non_dominated_sort(F: np.ndarray) -> list[list[int]]:
    """Fronts of row indices of ``F`` (all objectives minimised), best front first."""
    a, b = F[:, None, :], F[None, :, :]
    dominates = (a <= b).all(axis=2) & (a < b).any(axis=2)
    waiting = dominates.sum(axis=0)                   # number of rows that still dominate each row
    fronts = [np.flatnonzero(waiting == 0).tolist()]
    while True:
        following = []
        for p in fronts[-1]:
            for q in np.flatnonzero(dominates[p]).tolist():
                waiting[q] -= 1
                if waiting[q] == 0:
                    following.append(q)
        if not following:
            return fronts
        fronts.append(following)


def crowding_distance(F: np.ndarray, front: list[int]) -> np.ndarray:
    """Crowding distance of the members of ``front``, in the order of ``front``."""
    values = F[front]
    distance = np.zeros(len(front))
    for v in values.T:
        order = np.argsort(v, kind="stable")
        distance[order[[0, -1]]] = np.inf
        span = v[order[-1]] - v[order[0]]
        distance[order[1:-1]] += (v[order[2:]] - v[order[:-2]]) / (span if span != 0 else 1.0)
    return distance


def assess(F: np.ndarray) -> tuple[list[list[int]], np.ndarray, np.ndarray]:
    """Fronts of ``F``, and the front number and crowding distance of every row."""
    fronts, rank, crowding = non_dominated_sort(F), np.empty(len(F), dtype=int), np.empty(len(F))
    for r, front in enumerate(fronts):
        rank[front], crowding[front] = r, crowding_distance(F, front)
    return fronts, rank, crowding


def survival(S: np.ndarray, F: np.ndarray, size: int) -> Population:
    """The best ``size`` panels: whole fronts first, then the last front by decreasing crowding distance."""
    fronts, rank, crowding = assess(F)
    keep: list[int] = []
    for front in fronts:
        room = size - len(keep)
        if len(front) > room:
            front = [front[i] for i in np.argsort(-crowding[front], kind="stable")[:room]]
        keep += front
    return Population(S[keep], F[keep], rank[keep], crowding[keep])


def tournament(pop: Population, rng: np.random.Generator) -> int:
    """Index of the winner of a binary tournament: lower rank, then larger crowding distance."""
    a, b = int(rng.integers(0, len(pop.F))), int(rng.integers(0, len(pop.F)))
    if pop.rank[a] != pop.rank[b]:
        return a if pop.rank[a] < pop.rank[b] else b
    return a if pop.crowding[a] >= pop.crowding[b] else b


def offspring(pop: Population, w: np.ndarray, rate: float, st: dict, rng: np.random.Generator) -> np.ndarray:
    """One generation of children, as many as the population has panels."""
    children: list[np.ndarray] = []
    while len(children) < len(pop.F):
        pair = pop.S[tournament(pop, rng)], pop.S[tournament(pop, rng)]
        if rng.random() < st["crossover_rate"]:
            pair = one_point_crossover(*pair, rng)
        children += [guided_mutation(c, w, rate, rng) for c in pair]
    return np.array([cap_panel(c, w, st["K_max"]) for c in children[:len(pop.F)]])


def search(evaluate: Callable[[np.ndarray], tuple], w: np.ndarray, st: dict, rng: np.random.Generator,
           on_generation: Callable[[Population, np.ndarray, np.ndarray], None] | None = None) -> Population:
    """NSGA-II with the guided operators; returns the final population.

    ``evaluate`` maps a panel to (f1, f2, f3). ``on_generation`` receives the population after every
    survival step (first: the initial one) and the newly evaluated panels with their objectives.
    """
    P, rate = st["population"], st["mutation_factor"] / w.size
    S = np.array([cap_panel(s, w, st["K_max"])
                  for s in guided_population(P, w, st["gamma"], st["init_factor"], rng)])
    F = np.array([evaluate(s) for s in S], dtype=float)
    pop = Population(S, F, *assess(F)[1:])
    if on_generation:
        on_generation(pop, S, F)
    for _ in range(st["generations"]):
        S = offspring(pop, w, rate, st, rng)
        F = np.array([evaluate(s) for s in S], dtype=float)
        pop = survival(np.concatenate([pop.S, S]), np.concatenate([pop.F, F]), P)
        if on_generation:
            on_generation(pop, S, F)
    return pop


# ---- step 3: one panel from the Pareto front ----------------------------------------------------
def scale_objectives(F: np.ndarray) -> np.ndarray:
    """Every column scaled to [0, 1]; a constant column becomes 0."""
    low, span = F.min(axis=0), F.max(axis=0) - F.min(axis=0)
    return (F - low) / np.where(span == 0, 1.0, span)


def knee_scores(Fn: np.ndarray, a: int, b: int) -> np.ndarray:
    """Distance of every row of ``Fn`` to the straight line through rows ``a`` and ``b``; 0 if they coincide."""
    line = Fn[b] - Fn[a]
    length = np.linalg.norm(line)
    if length == 0:
        return np.zeros(len(Fn))
    return np.linalg.norm(np.cross(line, Fn[a] - Fn), axis=1) / length


def choose_panel(S: np.ndarray, F: np.ndarray, top_k: int, omega) -> tuple[np.ndarray, dict]:
    """The returned panel of a non-dominated set ``S`` with objectives ``F``, and its scores.

    All ties go to fewer genes, then to the lexicographically smaller list of gene indices.
    """
    panels = {tuple(np.flatnonzero(s).tolist()): i for i, s in enumerate(S)}      # merges identical panels
    order = [panels[genes] for genes in sorted(panels, key=lambda genes: (len(genes), genes))]
    S, F = S[order], F[order]                    # sorted by the tie rule, so the first of equals wins
    Fn = scale_objectives(F)
    knee = np.round(knee_scores(Fn, int(np.argmin(F[:, 0])), int(np.argmin(F[:, 1]))), DECIMALS)
    utility = np.round(Fn @ np.asarray(omega, dtype=float), DECIMALS)
    candidates = np.sort(np.argsort(-knee, kind="stable")[:top_k])
    best = int(candidates[np.argmin(utility[candidates])])
    return S[best], {"front_size": len(S), "objectives": F[best].tolist(), "knee_score": float(knee[best]),
                     "utility": float(utility[best])}


# ---- the method ---------------------------------------------------------------------------------
class PanelObjectives:
    """(f1, f2, f3) of a panel. Repeated panels are read from a cache, but every call is counted."""

    def __init__(self, fitness: WrapperFitness):
        self.fitness, self.n_evals = fitness, 0
        self._cache: dict[bytes, tuple[float, float, float]] = {}

    @property
    def n_distinct(self) -> int:
        """Number of different panels evaluated so far."""
        return len(self._cache)

    def __call__(self, s: np.ndarray) -> tuple[float, float, float]:
        self.n_evals += 1
        key = np.packbits(s).tobytes()
        if key not in self._cache:
            errors = self.fitness.fold_errors(s)
            self._cache[key] = (round(float(errors.mean()), DECIMALS), float(s.sum() / s.size),
                                round(float(errors.std(ddof=1)), DECIMALS))
        return self._cache[key]


def en_nsga2(fitness: WrapperFitness, ctx, rng: np.random.Generator, cfg: dict) -> OptResult:
    """Run EN-NSGA-II on one outer fold; see the module docstring for the meaning of the result fields.

    Args:
        fitness: shared wrapper; only ``fold_errors`` (balanced 3-NN error per inner fold) is used.
        ctx: fold context; the prior uses ``X_tr``, ``y_tr`` and ``n_classes``.
        rng: random generator seeded with 100 q + f.
        cfg: effective configuration with the section ``en_nsga2`` (``SETTINGS``).
    """
    st = cfg["en_nsga2"]
    w, info = elastic_net_prior(ctx.X_tr, ctx.y_tr, ctx.n_classes, st)
    evaluate = PanelObjectives(fitness)
    curve: list[float] = []
    size_curve: list[int] = []
    mean_size: list[float] = []

    def common_f(F):
        return fitness.alpha * F[:, 0] + (1.0 - fitness.alpha) * F[:, 1]

    def record(pop, S, F):
        values = common_f(F)
        i = int(np.argmin(values))
        if not curve or values[i] < curve[-1]:
            curve.append(float(values[i]))
            size_curve.append(int(S[i].sum()))
        else:
            curve.append(curve[-1])
            size_curve.append(size_curve[-1])
        mean_size.append(float(pop.S.sum(axis=1).mean()))

    pop = search(evaluate, w, st, rng, record)
    front = non_dominated_sort(pop.F)[0]
    mask, chosen = choose_panel(pop.S[front], pop.F[front], st["knee_top_k"], st["omega"])
    f = np.array([chosen["objectives"]])
    return OptResult(mask=mask, fitness=float(common_f(f)[0]), error=float(f[0, 0]), curve=curve,
                     size_curve=size_curve, mean_size_curve=mean_size, n_evals=evaluate.n_evals,
                     extra={**info, **chosen, "n_distinct_panels": evaluate.n_distinct})
