"""Tests of campaign v3 (PREREGISTRATION_v3.md, section 7). Pure functions, no file access.

Confirmatory: exact Wilcoxon signed-rank test on one difference per dataset (two-sided, or one-sided
with a margin for non-inferiority) and Holm's correction. Descriptive: Nadeau-Bengio corrected t-test,
Cliff's delta with a bootstrap interval, Friedman ranks with Holm against a control.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t

from analysis.stats import friedman_nemenyi, holm

DECIMALS = 10                       # differences are rounded before zeros and ties are looked for


@dataclass(frozen=True)
class SignedRank:
    """Result of the exact Wilcoxon signed-rank test."""

    p: float
    w_plus: float
    w_minus: float
    n_used: int                     # differences that are not zero
    n_zero: int                     # differences dropped because they are zero
    direction: str                  # "higher" | "lower" | "none"


def _null_counts(doubled_ranks) -> list[int]:
    """counts[w] = number of sign assignments whose doubled positive rank sum is w (exact integers)."""
    counts = [1]
    for r in doubled_ranks:
        shifted = [0] * r + counts
        counts = [a + b for a, b in zip(counts + [0] * r, shifted)]
    return counts


def exact_wilcoxon(differences, margin: float = 0.0, alternative: str = "two-sided") -> SignedRank:
    """Exact Wilcoxon signed-rank test of paired differences (first minus second method).

    ``margin`` is added before rounding. ``alternative`` "two-sided": p = min(1, 2 P(W <= min(W+, W-)));
    "greater": p = P(W+ >= observed W+). Zeros are dropped, ties share the average rank, and the
    p-value comes from all 2^m sign assignments of the m remaining ranks. All zero: p = 1.
    """
    if alternative not in ("two-sided", "greater"):
        raise ValueError(f"unknown alternative {alternative!r}")
    d = np.asarray(list(differences), dtype=float)
    if d.size == 0 or not np.isfinite(d).all():
        raise ValueError("the test needs one finite difference per dataset")
    d = np.round(d + margin, DECIMALS)
    used = d[d != 0]
    n_zero = int(d.size - used.size)
    if used.size == 0:
        return SignedRank(1.0, 0.0, 0.0, 0, n_zero, "none")
    ranks = [int(r) for r in np.rint(2 * rankdata(np.abs(used)))]      # doubled, so average ranks are integers
    plus = sum(r for r, x in zip(ranks, used) if x > 0)
    minus = sum(ranks) - plus
    counts, total = _null_counts(ranks), 2 ** used.size
    if alternative == "greater":
        p = sum(counts[plus:]) / total
    else:
        p = min(1.0, 2 * sum(counts[:min(plus, minus) + 1]) / total)
    direction = "higher" if plus > minus else "lower" if plus < minus else "none"
    return SignedRank(p, plus / 2, minus / 2, int(used.size), n_zero, direction)


def holm_with_missing(pvals: list[float | None]) -> list[float | None]:
    """Holm-adjusted p-values. A test that could not be computed (None) counts with p = 1 and stays None."""
    adjusted = holm([1.0 if p is None else p for p in pvals])
    return [None if p is None else a for p, a in zip(pvals, adjusted)]


def nadeau_bengio(differences, test_train_ratios) -> dict:
    """Corrected resampled t-test on the J paired fold differences of one dataset (two-sided).

    t = mean / sqrt((1/J + rho) s^2), with rho the mean of n_test / n_train and J - 1 degrees of freedom.
    """
    d = np.asarray(differences, dtype=float)
    J = d.size
    mean, var = float(d.mean()), float(d.var(ddof=1))
    if var == 0:
        t = 0.0 if mean == 0 else math.copysign(math.inf, mean)
    else:
        t = mean / math.sqrt((1 / J + float(np.mean(test_train_ratios))) * var)
    return {"t": t, "df": J - 1, "p": float(2 * student_t.sf(abs(t), J - 1)), "mean": mean}


def cliffs_delta(a, b, n_boot: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Cliff's delta P(a > b) - P(a < b) and its 95% percentile bootstrap interval.

    ``a`` and ``b`` are paired by run, so a bootstrap sample draws runs and takes both values of each.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("both methods need the same runs")
    signs = np.sign(a[:, None] - b[None, :]).astype(np.int8)
    rng = np.random.default_rng(seed)
    # a sample is a vector c of how often each run was drawn; its delta is c' S c / n^2
    drawn = rng.integers(0, a.size, size=(n_boot, a.size)) + a.size * np.arange(n_boot)[:, None]
    counts = np.bincount(drawn.ravel(), minlength=n_boot * a.size).reshape(n_boot, a.size).astype(float)
    boot = np.einsum("ij,ij->i", counts @ signs, counts) / a.size ** 2
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(signs.mean()), float(lo), float(hi)


def friedman_vs_control(scores: np.ndarray, control: int) -> dict:
    """Friedman test (n datasets x k methods, higher is better) with Holm against the control column.

    Adds ``z`` = (R_i - R_control) / sqrt(k (k + 1) / (6 n)), ``p_control`` (two-sided) and
    ``p_control_holm`` to the result of ``friedman_nemenyi``; the control itself has NaN.
    """
    res = friedman_nemenyi(scores)
    se = math.sqrt(res["k"] * (res["k"] + 1) / (6 * res["n"]))
    ranks = res["avg_ranks"]
    z = [math.nan if i == control else (r - ranks[control]) / se for i, r in enumerate(ranks)]
    p = [float(2 * norm.sf(abs(x))) for x in z]
    return {**res, "z": z, "p_control": p, "p_control_holm": holm(p)}
