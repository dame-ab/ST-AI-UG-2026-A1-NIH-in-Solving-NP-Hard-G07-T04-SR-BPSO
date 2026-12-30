"""MASA-PSO: multiscale-adaptive and size-adaptive PSO (Deng, Zhao and Han, IJCAI 2026, pp. 6689-6697).

Port of the search in ``PSO.py`` of https://github.com/HDD7/MASA-PSO at commit
8403ffab6bbb8d83880939b4944742c9eeeeb2f3 (SHA-256 of the file 5f5e0dc5...4fa987). Specification:
PREREGISTRATION_v3.md, Section 10, [C23]. Where paper and code differ, the code is followed.

The genes of D_tr are scaled to [0, 1], ranked by the maximal information coefficient (MIC) and cut to
the top 30%. Five blocks of particles search prefixes of that ranking of different lengths; the lengths
change when the global best stalls. The objective, maximised, is

    0.8 * balanced accuracy + 0.2 * distance score

with a 1-NN with Manhattan distance, leave-one-out on D_tr. Our two limits, ``K_max`` genes and
``max_evals`` evaluations, are switched off by setting them to None; then the search draws the same random
numbers in the same order as the released classes and returns the same panel (tests/test_v3_masa_pso.py).

The MIC needs minepy, which is not installed here: the rankings are read from ``data/mic_ranks``, written
by ``tools/make_mic_ranks.py``.

Three habits of the released code are easy to take for mistakes of this port:
* the velocity is pulled towards the best *fitness* of the exemplar, not towards its best position;
* the panel in use and the best panel of a particle are often the same array, and some steps write into it
  before they copy it. The best panel can therefore change after it was scored: in practice its first gene
  is overwritten by the next update of that particle, which can even empty a panel of one gene. The lines
  marked "in place" keep this, and every run logs ``n_changed_after_scoring``;
* the counter for the exemplars is not reset by an improvement.

The search and the distance score are derived from the released code, which has this licence:

    MIT License

    Copyright (c) 2025 HDD7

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

import hashlib
import json
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, pairwise_distances
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

from common.config import ROOT
from common.data import DATASET_SHA256
from common.optim import OptResult

SETTINGS = {
    "mic_top_frac": 0.3,                      # share of the genes kept after the MIC ranking
    "block_sizes": [13, 19, 20, 21, 27],      # particles per block; block b searches b/5 of the kept genes
    "max_iter": 100,
    "w": 0.8,
    "c": 1.49445,
    "v_max": 0.6,
    "threshold": 0.6,                         # a gene is on if its position is above this value
    "gamma": 0.8,                             # weight of the balanced accuracy
    "distance_min_genes": 46,                 # the distance score is 0 below this panel size
    "exemplar_gap": 7,                        # new exemplars after more than this many failed updates
    "length_gap": 5,                          # new lengths after this many iterations without a new best
    "elite_frac": 0.2,                        # share of a block that gets each elite strategy
    "elite_draw_frac": 0.6,                   # draws of the forward strategy, as a share of the length
    "K_max": 50,                              # our limit: genes per panel (None = off)
    "max_evals": 3040,                        # our limit: evaluations per outer fold (None = off)
}
RANK_DIR = ROOT / "data" / "mic_ranks"
RANK_FORMAT = 1
_CHECKSUM_DECIMALS = 6      # log2 values of the RNA-seq cohorts differ in the last bits between machines


# ---- data preparation and stored MIC rankings ---------------------------------------------------
class RankingError(RuntimeError):
    """The stored MIC ranking of a fold is missing, damaged or belongs to other data."""


def scale_training(X_tr: np.ndarray) -> np.ndarray:
    """D_tr scaled gene by gene to [0, 1] with its own minimum and maximum, as float32."""
    return MinMaxScaler(feature_range=(0, 1)).fit_transform(X_tr).astype(np.float32)


def n_kept(n_genes: int, top_frac: float) -> int:
    """Number of genes that survive the MIC filter."""
    return int(top_frac * n_genes)


def training_checksum(X_tr: np.ndarray, y_tr: np.ndarray, dataset: str) -> str:
    """SHA-256 of one outer-training part: registered data file, samples, genes and labels, in order.

    Values enter rounded to 6 decimals, so that a different last bit of a logarithm does not matter.
    """
    h = hashlib.sha256(f"{dataset}|{DATASET_SHA256.get(dataset)}|{X_tr.shape}|".encode())
    h.update(np.rint(np.asarray(X_tr, dtype=np.float64) * 10.0**_CHECKSUM_DECIMALS).astype("<i8").tobytes())
    h.update(np.asarray(y_tr).astype("<i8").tobytes())
    return h.hexdigest()


def rank_path(dataset: str, q: int, directory: Path | None = None) -> Path:
    """File with the rankings of all outer folds of run ``q``."""
    return Path(directory or RANK_DIR) / dataset / f"run_{q:02d}.npz"


def _refuse(path: Path, dataset: str, q: int, why: str) -> RankingError:
    return RankingError(f"MIC ranking {path}: {why}. Get the file with git pull, or make it with "
                        f"tools/make_mic_ranks.py --datasets {dataset} --runs {q} (see its header).")


def load_ranking(X_tr: np.ndarray, y_tr: np.ndarray, dataset: str, q: int, f: int, top_frac: float,
                 directory: Path | None = None) -> np.ndarray:
    """Indices of the kept genes of fold ``f`` in run ``q``, highest MIC first.

    Raises:
        RankingError: if the file is missing or damaged, or was not made from exactly this D_tr.
    """
    path = rank_path(dataset, q, directory)
    if not path.exists():
        raise _refuse(path, dataset, q, "the file is missing")
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            order = z[f"order_f{f}"].astype(np.int64)
        stored = (meta["format"], meta["dataset"], meta["run"], meta["top_frac"])
        checksum = meta["d_tr_sha256"][str(f)]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as exc:
        raise _refuse(path, dataset, q, f"the file is damaged or has no fold {f} ({exc!r})") from exc
    if stored != (RANK_FORMAT, dataset, q, top_frac):
        raise _refuse(path, dataset, q, f"the file is for {stored}, not {(RANK_FORMAT, dataset, q, top_frac)}")
    if checksum != training_checksum(X_tr, y_tr, dataset):
        raise _refuse(path, dataset, q, f"it was made from other training data than fold {f} of run {q}")
    N = X_tr.shape[1]
    if order.size != n_kept(N, top_frac) or np.unique(order).size != order.size or order.max(initial=0) >= N:
        raise _refuse(path, dataset, q, f"the gene list of fold {f} is not valid")
    return order


# ---- objective ----------------------------------------------------------------------------------
class Score(NamedTuple):
    """Objective of one panel and its two parts."""

    fitness: float
    bacc: float
    distance: float


class BudgetSpent(Exception):
    """The evaluation limit is reached; the search ends with the best panel so far."""


def plain_mean(values: list[float]) -> float:
    """Mean with one addition after the other, as in the released code. ``sum`` and ``np.mean`` round
    differently, which is enough to change the search."""
    total = 0.0
    for v in values:
        total += v
    return total / len(values)


def _drop_outliers(D: np.ndarray, value: float) -> np.ndarray:
    """Copy of ``D`` with entries more than 3 away from their row mean replaced by ``value``."""
    out = D.copy()
    out[np.abs(D - np.mean(D, axis=1)[:, np.newaxis]) > 3] = value
    return out


def _mahalanobis_length(rows: list[np.ndarray]) -> np.float32:
    """Mean over the samples of sqrt(x' C^+ x), x = the three distances of a sample, C = their covariance."""
    X = np.vstack(rows)
    inv_cov = np.linalg.pinv(np.cov(X)).astype(np.float32)
    return np.mean(np.diagonal(np.sqrt(np.dot(np.dot(X.T, inv_cov), X))))


def distance_score(Z: np.ndarray, y: np.ndarray, manhattan: np.ndarray, min_genes: int) -> float:
    """Distance score of the released ``fast_cal``; 0 for fewer than ``min_genes`` genes or above 0.9."""
    d = Z.shape[1]
    if d < min_genes:
        return 0.0
    norms = np.linalg.norm(Z, axis=1)
    euclidean = pairwise_distances(Z, metric="euclidean")
    cosine = 1 - np.dot(Z, Z.T) / (norms[:, np.newaxis] * norms[np.newaxis, :])
    cosine[np.isnan(cosine)] = 0
    within, between = [], []
    for label in np.unique(y):
        own, other = np.where(y == label)[0], np.where(y != label)[0]
        if own.size <= 1:
            continue
        near = [_drop_outliers(D[own][:, own], 0) for D in (manhattan, euclidean, cosine)]
        within.append(_mahalanobis_length([np.max(D, axis=1) for D in near]))
        far = [_drop_outliers(D[own][:, other], v) for D, v in ((manhattan, 99999), (euclidean, 99999), (cosine, 1.1))]
        between.append(_mahalanobis_length([np.min(D, axis=1) for D in far]))
    score = 1 / (1 + np.exp(-1 * (np.mean(within) - np.mean(between)) / 5 / np.sqrt(d ** 3)))
    return 0.0 if score > 0.9 else float(score)


class Objective:
    """Scores panels on D_tr and counts every fitness computation, also that of an empty panel."""

    def __init__(self, X: np.ndarray, y: np.ndarray, n_classes: int, st: dict):
        self.X, self.y, self.n_classes = X, y, n_classes
        self.gamma, self.min_genes, self.max_evals = st["gamma"], st["distance_min_genes"], st["max_evals"]
        self.n_evals = 0

    def require_budget(self) -> None:
        """Raise ``BudgetSpent`` if no evaluation is left; called before a particle is changed."""
        if self.max_evals is not None and self.n_evals >= self.max_evals:
            raise BudgetSpent

    def _combine(self, bacc: float, distance: float) -> Score:
        return Score(self.gamma * bacc + (1 - self.gamma) * distance, bacc, distance)

    @staticmethod
    def _manhattan(Z: np.ndarray) -> np.ndarray:
        return (pairwise_distances(Z, metric="manhattan") / Z.shape[1]).astype(np.float32)

    def leave_one_out(self, panel: np.ndarray, with_distance: bool = True) -> Score:
        """Score with the leave-one-out 1-NN; a distance tie goes to the smaller sample index."""
        self.require_budget()
        self.n_evals += 1
        Z = self.X[:, panel]
        if Z.shape[1] == 0:
            return Score(0.0, 0.0, 0.0)
        D = self._manhattan(Z)
        others = D.copy()
        np.fill_diagonal(others, np.inf)
        hit = self.y[np.argmin(others, axis=1)] == self.y
        total = np.bincount(self.y, minlength=self.n_classes)
        correct = np.bincount(self.y[hit], minlength=self.n_classes)
        recalls = [int(correct[k]) / int(total[k]) for k in range(self.n_classes) if total[k]]
        bacc = plain_mean(recalls)
        if not with_distance:
            return self._combine(bacc, 0.0)
        return self._combine(bacc, distance_score(Z, self.y, D, self.min_genes))

    def on_training_samples(self, panel: np.ndarray) -> Score:
        """Score of the elite strategies: the 1-NN predicts the samples it was fitted on."""
        self.require_budget()
        self.n_evals += 1
        Z = np.delete(self.X, np.flatnonzero(~panel), axis=1)
        if Z.shape[1] == 0:
            return Score(0.0, 0.0, 0.0)
        pred = KNeighborsClassifier(n_neighbors=1, p=1).fit(Z, self.y).predict(Z)
        bacc = balanced_accuracy_score(self.y, pred)
        return self._combine(bacc, distance_score(Z, self.y, self._manhattan(Z), self.min_genes))


# ---- search -------------------------------------------------------------------------------------
def keep_highest(on: np.ndarray, value: np.ndarray, limit: int | None) -> np.ndarray:
    """``on``, reduced to the ``limit`` genes with the highest ``value``; ties go to the higher MIC rank."""
    idx = np.flatnonzero(on)
    if limit is None or idx.size <= limit:
        return on
    out = np.zeros_like(on)
    out[idx[np.argsort(-value[idx], kind="stable")[:limit]]] = True
    return out


class Particle:
    """One particle. Genes are numbered by MIC rank; only the first ``dim`` of them count.

    ``on`` and ``best_on`` may be the same array, see the module docstring.
    """

    def __init__(self, home: int, dim: int, objective: Objective, rng, st: dict):
        n = objective.X.shape[1]
        self.objective, self.rng, self.st, self.dim = objective, rng, st, dim
        self.pos = rng.random(n)
        self.vel = self._velocity(rng.random(n))
        rng.random(n)                                 # drawn and not used by the released code
        self.exemplar = np.full(n, home)              # index of a particle in the whole swarm, per gene
        self.failures = 0
        self.forget = 0.0                             # fitness lost at the last shortening
        self.on = self.pos > st["threshold"]
        self.on[dim:] = False
        self._limit()
        self.score = self.best = objective.leave_one_out(self.panel(), with_distance=False)
        self.best_on = self.on

    def _velocity(self, u: np.ndarray) -> np.ndarray:
        v = self.st["v_max"]
        return u * (v - -v) + -v

    def panel(self) -> np.ndarray:
        """Mask over all kept genes of the panel in use."""
        out = self.on.copy()
        out[self.dim:] = False
        return out

    def _limit(self) -> None:
        self.on[:self.dim] = keep_highest(self.on[:self.dim], self.pos[:self.dim], self.st["K_max"])

    def _keep_if_best(self) -> bool:
        if not self.score.fitness > self.best.fitness:
            return False
        self.best, self.best_on = self.score, self.on
        return True

    def update(self, best_fitness: np.ndarray) -> None:
        """Move, decode and score; ``best_fitness`` holds the best fitness of every particle."""
        self.objective.require_budget()
        d, st, v_max = self.dim, self.st, self.st["v_max"]
        pos = self.pos[:d]
        vel = st["w"] * self.vel[:d] + st["c"] * self.rng.random(d) * (best_fitness[self.exemplar[:d]] - pos)
        vel = np.where(vel > v_max, v_max, np.where(vel < -v_max, -v_max, vel))
        pos = pos + vel
        low = pos < 0
        pos, vel = np.where(low, np.abs(pos), pos), np.where(low, -vel, vel)
        high = pos > 1
        pos, vel = np.where(high, pos - 1, pos), np.where(high, -vel, vel)
        self.pos[:d], self.vel[:d] = pos, vel
        on = pos > st["threshold"]
        self._overwrite_first(bool(on[0]))
        self.on = self.on.copy()
        self.on[:d] = on
        self._limit()
        self.score = self.objective.leave_one_out(self.panel())
        if not self._keep_if_best():
            self.failures += 1

    def _overwrite_first(self, value: bool) -> None:
        """Gene 0 is written in place, before the copy; it must not become gene K_max + 1 of a best panel."""
        limit = self.st["K_max"]
        if value and limit is not None and not self.on[0] and self.on[:self.dim].sum() >= limit:
            return
        self.on[0] = value

    def resize(self, dim: int) -> None:
        """Give the particle a new length: new genes are drawn, or the last ones are dropped."""
        if dim == self.dim:
            return
        self.objective.require_budget()
        old, before = self.dim, self.score.fitness
        if dim > old:
            u = self.rng.random((dim - old, 2))       # position and velocity of one gene after the other
            self.pos[old:dim], self.vel[old:dim] = u[:, 0], self._velocity(u[:, 1])
            self.on[old:dim] |= u[:, 0] > self.st["threshold"]                            # in place
        else:
            self.on[dim:old] = False                                                      # in place
        self.on = self.on.copy()
        self.dim = dim
        self._limit()
        self.score = self.objective.leave_one_out(self.panel())
        if dim < old:
            self.forget = before - self.score.fitness
        self._keep_if_best()

    def elite_forward(self, counts: np.ndarray) -> None:
        """Elite forward learning: genes drawn by how often the best panels of the elite blocks use them."""
        self.objective.require_budget()
        d, t = self.dim, self.st["threshold"]
        total = np.sum(counts[:d])
        if total == 0:                                # the released code stops with an error here
            return
        probability = counts[:d] / total
        drawn = np.zeros(self.on.size, dtype=bool)
        drawn[self.rng.choice(d, int(self.st["elite_draw_frac"] * d), p=probability)] = True
        drawn[:d] = keep_highest(drawn[:d], probability, self.st["K_max"])
        score = self.objective.on_training_samples(drawn)
        if not score.fitness > self.score.fitness:
            return
        self.pos[:d] = self.rng.uniform(np.where(drawn[:d], t, 0), np.where(drawn[:d], 1, t))
        self.on[:] = self.pos > t                                                         # in place
        self.on = self.on.copy()
        self.score = score
        self._keep_if_best()

    def elite_opposite(self, low: np.ndarray, high: np.ndarray) -> None:
        """Elite opposition-based learning: positions mirrored within the bounds of the forgetful particles."""
        self.objective.require_budget()
        d, t = self.dim, self.st["threshold"]
        self.rng.random(d)                            # drawn and overwritten by the released code
        low, high = low[:d], high[:d]
        pos = self.rng.uniform(low, high) * (high + low) - self.pos[:d]
        panel = np.zeros(self.on.size, dtype=bool)
        panel[:d] = keep_highest(~(pos < t), pos, self.st["K_max"])
        score = self.objective.on_training_samples(panel)
        if not score.fitness > self.score.fitness:
            return
        self.pos[:d] = pos
        on = self.pos > t
        on[:d] &= panel[:d]
        self.on[:] = on                                                                   # in place, no copy
        self.score = score
        self._keep_if_best()


class Swarm:
    """Five blocks of particles with their global best (``best_on`` is a view, see the module docstring)."""

    def __init__(self, objective: Objective, rng, st: dict, sort_kind: str | None = "stable"):
        n, self.sizes = objective.X.shape[1], list(st["block_sizes"])
        self.objective, self.rng, self.st, self.sort_kind = objective, rng, st, sort_kind
        n_blocks = len(self.sizes)
        self.lengths = [int(np.ceil(n * (b + 1) / n_blocks)) for b in range(n_blocks)]
        self.first = [sum(self.sizes[:b]) for b in range(n_blocks)]
        self.max_length = n
        self.best, self.best_on, self.best_block = Score(-np.inf, 0.0, 0.0), np.zeros(n, dtype=bool), 0
        self.scored_on = self.best_on                 # copy of the best panel as it was scored
        self.stalled = 0                              # iterations without a new global best
        self.longest_won = 0                          # length changes in a row won by the longest block
        self.n_length_changes = 0
        rng.random(n)                                 # drawn and not used by the released code
        self.blocks = [[Particle(self.first[b] + i, self.lengths[b], objective, rng, st)
                        for i in range(self.sizes[b])] for b in range(n_blocks)]
        self.best_fitness = np.array([p.best.fitness for p in self.particles()])
        self._learning = [[0.05 + 0.45 * (np.exp((10 * k) / (size - 1)) - 1) / (np.exp(10) - 1)
                           for k in range(size)] for size in self.sizes]
        self._rank()

    def particles(self) -> list[Particle]:
        """All particles, block after block."""
        return [p for block in self.blocks for p in block]

    def _rank(self) -> None:
        """Probability of every particle to learn from others. As released, particle i gets the value of
        the i-th entry of the sorting permutation, not of its own rank."""
        self.learning = [[table[k] for k in np.argsort([-p.score.fitness for p in block], kind=self.sort_kind)]
                         for table, block in zip(self._learning, self.blocks)]

    def _note(self, b: int, i: int) -> bool:
        """Refresh the shared best fitness of a particle and the global best; True if the latter improved."""
        p = self.blocks[b][i]
        self.best_fitness[self.first[b] + i] = p.best.fitness
        if not p.best.fitness > self.best.fitness:
            return False
        self.best, self.best_on, self.best_block = p.best, p.best_on[:p.dim], b
        self.scored_on = self.best_on.copy()
        self.stalled = 0
        return True

    def _pick(self, n: int) -> int:
        """Random index as released: the ceiling of u (n - 1), so index 0 is practically never picked."""
        return int(np.ceil(self.rng.random() * (n - 1)))

    def _renew_exemplars(self, b: int, i: int) -> None:
        """New exemplars gene by gene: the better of two random particles of blocks that are long enough."""
        p, own, n_blocks = self.blocks[b][i], self.first[b] + i, len(self.blocks)
        for d in range(p.dim):
            if not self.rng.random() < self.learning[b][i]:
                p.exemplar[d] = own
                continue
            b1, b2 = self._pick(n_blocks), self._pick(n_blocks)
            for _ in range(sum(self.sizes)):
                if self.lengths[b1] >= p.dim and self.lengths[b2] >= p.dim:
                    first = self.first[b1] + self._pick(self.sizes[b1])
                    second = self.first[b2] + self._pick(self.sizes[b2])
                    p.exemplar[d] = first if self.best_fitness[first] >= self.best_fitness[second] else second
                    break
                b1, b2 = self._pick(n_blocks), self._pick(n_blocks)
        p.failures = 0

    def iterate(self) -> None:
        """One iteration: update every particle, then change the lengths if the global best has stalled."""
        improved = False
        for b, block in enumerate(self.blocks):
            for i, p in enumerate(block):
                self.objective.require_budget()
                if p.failures > self.st["exemplar_gap"]:
                    self._renew_exemplars(b, i)
                p.update(self.best_fitness)
                self._rank()
                improved |= self._note(b, i)
        self.stalled += not improved
        if self.stalled >= self.st["length_gap"]:
            self._change_lengths()
            self.stalled = 0

    def _change_lengths(self) -> None:
        """Fit the lengths of the other blocks to the block with the highest mean fitness."""
        means = [plain_mean([p.score.fitness for p in block]) for block in self.blocks]
        keep = int(np.argmax(means))
        if self.lengths[keep] == self.max_length:
            self.longest_won += 1
            if self.longest_won < self.st["length_gap"]:
                return
            keep = int((self.best_block + keep) / 2)
        else:
            self.longest_won = 0
        self.n_length_changes += 1
        new_max = self.lengths[keep]
        elite = [p.best_on for length, block in zip(self.lengths, self.blocks) if length <= new_max for p in block]
        counts = np.sum(np.array(elite), axis=0)
        others = [b for b in range(len(self.blocks)) if b != keep]
        for step, b in enumerate(others, start=1):
            self.lengths[b] = int(np.ceil(new_max * step / len(self.blocks)))
            for i, p in enumerate(self.blocks[b]):
                p.resize(self.lengths[b])
                self._note(b, i)
            self._teach_forgetful(b, counts)
        self.max_length = new_max

    def _teach_forgetful(self, b: int, counts: np.ndarray) -> None:
        """Elite strategies for the particles of a block whose fitness rose when they were shortened."""
        block = self.blocks[b]
        forget = np.array([p.forget for p in block])
        if not (forget < 0).any():
            return
        positions = np.array([p.pos for p, lost in zip(block, forget) if lost < 0])
        positions[positions == 0] = np.nan
        low, high = np.nanmin(positions, axis=0), np.nanmax(positions, axis=0)
        n = int(self.st["elite_frac"] * len(block))
        for place, i in enumerate(np.argsort(forget, kind=self.sort_kind)[:2 * n]):
            if not forget[i] < 0:
                continue
            if place < n:
                block[i].elite_opposite(low, high)
            else:
                block[i].elite_forward(counts)
            self._note(b, int(i))


class SearchResult(NamedTuple):
    """The swarm at the end and its history, one value after initialisation and after every iteration."""

    swarm: Swarm
    curve: list[float]
    size_curve: list[int]
    mean_size_curve: list[float]


def search(X: np.ndarray, y: np.ndarray, n_classes: int, rng, st: dict,
           sort_kind: str | None = "stable") -> SearchResult:
    """Run the swarm on the kept genes.

    Args:
        X: scaled D_tr (float32) restricted to the kept genes, highest MIC first.
        y: labels ``0..n_classes-1``.
        rng: ``numpy.random.Generator``, or ``RandomState`` to repeat the stream of the released code.
        st: settings, see ``SETTINGS``.
        sort_kind: numpy sort for the two rankings of particles. The released code uses numpy's default,
            whose order among ties depends on the processor; "stable" gives the same order everywhere.
    """
    if st["max_evals"] is not None and st["max_evals"] <= sum(st["block_sizes"]):
        raise ValueError("max_evals must allow more than the initial evaluations")
    curve, size_curve, mean_size_curve = [], [], []

    def record(best_fitness: float, size: int) -> None:
        curve.append(float(best_fitness))
        size_curve.append(size)
        mean_size_curve.append(float(np.mean([p.panel().sum() for p in swarm.particles()])))

    with np.errstate(invalid="ignore", divide="ignore"):      # as in the released code, NaN never wins
        swarm = Swarm(Objective(X, y, n_classes, st), rng, st, sort_kind)
        start = max(swarm.particles(), key=lambda p: p.best.fitness)
        record(start.best.fitness, int(start.panel().sum()))
        for _ in range(st["max_iter"]):
            n_before = swarm.objective.n_evals
            try:
                swarm.iterate()
            except BudgetSpent:
                if swarm.objective.n_evals > n_before:         # an iteration cut short by the limit
                    record(swarm.best.fitness, int(swarm.best_on.sum()))
                break
            record(swarm.best.fitness, int(swarm.best_on.sum()))
    return SearchResult(swarm, curve, size_curve, mean_size_curve)


def masa_pso(fitness, ctx, rng: np.random.Generator, cfg: dict) -> OptResult:
    """MASA-PSO on one outer-training part.

    Args:
        fitness: shared wrapper fitness; not used, because the method has its own objective.
        ctx: fold context (X_tr, y_tr, n_classes, dataset, q, f); the test fold is not in it.
        rng: random generator seeded with 100 q + f.
        cfg: configuration with the settings in ``cfg["masa_pso"]``.

    Returns:
        The best panel. ``fitness`` and ``curve`` are the objective of the method, which is *maximised*, so
        they cannot be compared with F of the other methods. ``error`` is 1 - balanced accuracy of the panel
        as scored in the search.
    """
    st = cfg["masa_pso"]
    order = load_ranking(ctx.X_tr, ctx.y_tr, ctx.dataset, ctx.q, ctx.f, st["mic_top_frac"])
    X = scale_training(ctx.X_tr).T[order].T
    swarm, curve, size_curve, mean_size_curve = search(X, ctx.y_tr, ctx.n_classes, rng, st)
    mask = np.zeros(ctx.X_tr.shape[1], dtype=bool)
    mask[order[np.flatnonzero(swarm.best_on)]] = True
    extra = {"objective": "maximised", "mic_order_sha256": hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
             "search_dim": int(order.size), "n_iterations": len(curve) - 1,
             "n_length_changes": swarm.n_length_changes, "lengths": swarm.lengths,
             "distance_score": float(swarm.best.distance),
             "n_scored": int(swarm.scored_on.sum()),
             "n_changed_after_scoring": int(np.sum(swarm.scored_on != swarm.best_on))}
    return OptResult(mask=mask, fitness=float(swarm.best.fitness), error=1.0 - float(swarm.best.bacc), curve=curve,
                     size_curve=size_curve, mean_size_curve=mean_size_curve, n_evals=swarm.objective.n_evals,
                     extra=extra)
