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
