"""Cardinality-bounded sparsity repair R (paper Section 3.2 (4), Algorithm 2).

* Empty mask: one gene j is drawn with probability phi_j / sum phi and switched on.
* 1 <= ||s||_0 <= K_max: unchanged.
* Otherwise S = selected genes ranked by decreasing phi (ties: smaller index).
  Phase A (redundancy): visit S from the lowest rank upwards; remove S[q] if |rho(S[q], k)| > tau
  for some higher-ranked k (S[1..q-1], all still in S); stop as soon as |S| <= K_max.
  Phase B (relevance): drop the lowest-ranked genes until |S| = K_max.

rho_jk = z_j^T z_k / n_tr on the z-scored D_tr (a constant gene has z = 0, hence rho = 0).
Correlations are computed on demand; no N x N matrix is ever stored.

Ablation switches: ``enforce_budget=False`` (V3) repairs empty masks only;
``redundancy=False`` (V4) skips Phase A.
"""
from __future__ import annotations

import numpy as np


class SparsityRepair:
    """Callable repair operator R(s) of Algorithm 2.

    Call it as ``R(s, rng)``: it returns a mask with 1 <= ||s||_0 <= K_max (or only a non-empty
    mask when ``enforce_budget`` is False). The input mask is never modified in place.
    """

    def __init__(self, Z: np.ndarray | None, phi: np.ndarray, K_max: int, tau: float,
                 enforce_budget: bool = True, redundancy: bool = True, corr=None):
        """Build the operator for one outer fold.

        Args:
            Z: z-scored D_tr (n_tr x N, population std, constant columns = 0).
            phi: relevance weights of Eq. (5), used for ranking and for refilling empty masks.
            K_max: largest allowed subset size.
            tau: correlation threshold of Phase A.
            enforce_budget: False gives ablation V3 (only empty masks are repaired).
            redundancy: False gives ablation V4 (Phase A is skipped).
            corr: optional ``corr(j, ks) -> array of rho_jk`` that replaces Z (used by the unit
                test of the walkthrough).
        """
        self.phi = np.asarray(phi, dtype=float)
        self.p_empty = self.phi / self.phi.sum()
        self.K_max = int(K_max)
        self.tau = float(tau)
        self.enforce_budget = enforce_budget
        self.redundancy = redundancy
        if corr is None:
            n = Z.shape[0]
            corr = lambda j, ks: (Z[:, ks].T @ Z[:, j]) / n  # noqa: E731
        self.corr = corr
        # diagnostics, reported in the run log through stats()
        self.n_calls = self.n_empty = self.n_pruned_A = self.n_pruned_B = self.n_acted = 0

    def __call__(self, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        self.n_calls += 1
        s = np.asarray(s, dtype=bool)
        m = int(s.sum())
        if m == 0:
            self.n_empty += 1
            s = s.copy()
            s[rng.choice(s.size, p=self.p_empty)] = True
            return s
        if not self.enforce_budget or m <= self.K_max:
            # Most calls end here: in the 30-run logs the repair acts on only 0.09 % (colon) to
            # 3.2 % (lung) of its calls, which is why ablations V3 and V4 change nothing.
            return s
        self.n_acted += 1
        idx = np.flatnonzero(s)
        S = idx[np.lexsort((idx, -self.phi[idx]))]          # decreasing phi, ties smaller j
        keep = np.ones(S.size, dtype=bool)
        size = S.size
        if self.redundancy:
            # Genes ranked above S[q] are all still kept here (we only ever remove the current
            # one), so S[:q] is exactly the set of higher-ranked survivors.
            for q in range(S.size - 1, 0, -1):               # lowest rank upwards, down to rank 2
                if size <= self.K_max:
                    break
                if np.any(np.abs(self.corr(S[q], S[:q])) > self.tau):
                    keep[q] = False
                    size -= 1
                    self.n_pruned_A += 1
        S = S[keep]
        if S.size > self.K_max:                               # Phase B
            self.n_pruned_B += S.size - self.K_max
            S = S[: self.K_max]
        out = np.zeros_like(s)
        out[S] = True
        return out

    def stats(self) -> dict:
        """Counters accumulated over every call, for the run log."""
        return {"repair_calls": self.n_calls, "repair_empty": self.n_empty, "repair_acted": self.n_acted,
                "pruned_redundancy": self.n_pruned_A, "pruned_relevance": self.n_pruned_B}


class MRMRRepair:
    """Hard-cardinality greedy mRMR repair (Phase 2 revision R2, revision guide Eq. 1).

    Same contract as :class:`SparsityRepair`: ``R(s, rng)`` returns a mask with 1 <= ||s||_0 <= K_max
    and never modifies its input.

    * Empty mask: one gene drawn with probability phi_j / sum phi is switched on.
    * 1 <= ||s||_0 <= K_max: unchanged.
    * ||s||_0 > K_max:
      1. cost guard: if more than ``guard * K_max`` genes are on, only the ``guard * K_max`` most
         relevant are kept (ranked by decreasing phi, ties: smaller index);
      2. greedy mRMR: while |S| > K_max, remove
             j* = argmin_{j in S} [ phi_j - 1/(|S|-1) * sum_{k in S, k != j} |rho_jk| ],
         ties broken by removing the lower-ranked gene. The result has exactly K_max genes.

    rho is the Pearson correlation on the z-scored D_tr (constant gene: rho = 0). The |S| x |S|
    correlation block is computed once per call and the redundancy sums are updated after every
    removal, so a call costs O(|S|^2 n_tr) for the block plus O(|S|^2) for the loop, with
    |S| <= guard * K_max.

    Ablation switches: ``enforce_budget=False`` (V3) repairs empty masks only; ``redundancy=False``
    (V4) drops the redundancy term, i.e. keeps the K_max most relevant genes.
    """

    def __init__(self, Z: np.ndarray, phi: np.ndarray, K_max: int, guard: int = 4,
                 enforce_budget: bool = True, redundancy: bool = True):
        self.Z = Z
        self.n = Z.shape[0]
        self.phi = np.asarray(phi, dtype=float)
        self.p_empty = self.phi / self.phi.sum()
        self.K_max = int(K_max)
        self.cap = int(guard) * self.K_max
        self.enforce_budget = enforce_budget
        self.redundancy = redundancy
        # diagnostics, reported in the run log through stats()
        self.n_calls = self.n_empty = self.n_acted = self.n_pruned_guard = self.n_pruned_mrmr = 0

    def __call__(self, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        self.n_calls += 1
        s = np.asarray(s, dtype=bool)
        m = int(s.sum())
        if m == 0:
            self.n_empty += 1
            s = s.copy()
            s[rng.choice(s.size, p=self.p_empty)] = True
            return s
        if not self.enforce_budget or m <= self.K_max:
            return s
        self.n_acted += 1
        idx = np.flatnonzero(s)
        S = idx[np.lexsort((idx, -self.phi[idx]))]          # decreasing phi, ties smaller j
        if S.size > self.cap:                                # cost guard
            self.n_pruned_guard += S.size - self.cap
            S = S[: self.cap]
        if self.redundancy:
            Zs = self.Z[:, S]
            C = np.abs(Zs.T @ Zs) / self.n
            np.fill_diagonal(C, 0.0)
            red = C.sum(axis=1)
            phi_S = self.phi[S]
            alive = np.ones(S.size, dtype=bool)
            size = S.size
            while size > self.K_max:
                score = np.where(alive, phi_S - red / (size - 1), np.inf)
                j = int(np.flatnonzero(score == score.min())[-1])   # tie -> lowest-ranked gene
                alive[j] = False
                red -= C[:, j]
                size -= 1
                self.n_pruned_mrmr += 1
            S = S[alive]
        else:
            self.n_pruned_mrmr += S.size - self.K_max
            S = S[: self.K_max]
        out = np.zeros_like(s)
        out[S] = True
        return out

    def stats(self) -> dict:
        """Counters accumulated over every call, for the run log."""
        return {"repair_calls": self.n_calls, "repair_empty": self.n_empty, "repair_acted": self.n_acted,
                "pruned_guard": self.n_pruned_guard, "pruned_mrmr": self.n_pruned_mrmr}


class RandomTruncationRepair:
    """Control operator of Study 4 (PREREGISTRATION_v3.md, Section 8, arm c).

    Same contract as :class:`MRMRRepair`, but a mask with more than K_max genes keeps K_max of its
    selected genes, drawn uniformly without replacement from the generator of the search. Relevance is
    used only to refill an empty mask.
    """

    def __init__(self, Z, phi: np.ndarray, K_max: int):
        self.p_empty = np.asarray(phi, dtype=float) / np.sum(phi)
        self.K_max = int(K_max)
        self.n_calls = self.n_empty = self.n_acted = self.n_pruned = 0

    def __call__(self, s: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        self.n_calls += 1
        s = np.asarray(s, dtype=bool)
        m = int(s.sum())
        if 1 <= m <= self.K_max:
            return s
        if m == 0:
            self.n_empty += 1
            keep = rng.choice(s.size, p=self.p_empty)
        else:
            self.n_acted += 1
            self.n_pruned += m - self.K_max
            keep = rng.choice(np.flatnonzero(s), size=self.K_max, replace=False)
        out = np.zeros_like(s)
        out[keep] = True
        return out

    def stats(self) -> dict:
        """Counters accumulated over every call, for the run log."""
        return {"repair_calls": self.n_calls, "repair_empty": self.n_empty, "repair_acted": self.n_acted,
                "pruned_random": self.n_pruned}
