"""The confirmatory comparisons of PREREGISTRATION_v3.md (sections 5-9) as data, and their decisions.

``families(decision)`` lists every pre-registered across-dataset test for a pilot decision (GO-A, GO-B
or NO-GO). ``run_family`` computes one family from a function value(dataset, row, metric), and
``g2_outcome``, ``repair_claims`` and ``mutation_claim`` apply the decision rules. No file access.

Metrics: "bacc" (3-NN), "stab" (Nogueira), "size", "bacc_svm_linear", "bacc_rf".
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from analysis.inference import exact_wilcoxon, holm_with_missing

ALPHA = 0.05
NI_MARGIN = 0.02
RUNS = tuple(range(1, 31))
K_OUT = 5
OLD_DATASETS = ("colon", "ALLAML", "GLIOMA", "lung", "Prostate_GE", "GLI_85", "CLL_SUB_111")
NEW_DATASETS = ("TOX_171", "SMK_CAN_187", "Carcinom")
MICROARRAY = OLD_DATASETS + NEW_DATASETS
PILOT_DATASETS = ("colon", "GLI_85")
RNASEQ = ("TCGA_STAD", "TCGA_UCEC")              # reported per cohort, never in an across-dataset test
SHA256 = {
    "colon": "ffcdeba03eb67cec403fa1dc9f827c22a6e2c57786bf3e01dfe1b4b3e25e0a2f",
    "ALLAML": "068afe0fe1021932e1e7d801294c267de8aeaa9d41899acfac024e72b0d44c1e",
    "GLIOMA": "c31cd32edd770c7a102729839e670e588bc959a591e0eae5a0676c9ca11d4c4f",
    "lung": "ecd10b5edd8bd5c710ffb4c0c90c832d6279124331c16b8e71e82ba6f0db4f79",
    "Prostate_GE": "050b598534dbc662f23e30f39b41354b61d02ab8567837bcf9b1091c1c636ab4",
    "GLI_85": "c1170b0b7ef8dc8e5d4982deb179da81035c766a5c2b74aff55270d65007b57a",
    "CLL_SUB_111": "2084fd7418479f70d8c3d9b46bd7e8525c6c1e46b78be7222e389b0c8cf9643f",
    "TOX_171": "f52f57e61775b7830c84750456d7fadfd220d1cc8eed26419c3390eb9216cc84",
    "SMK_CAN_187": "96ff62a9dad001b4bb28a5c31f69e9c41fb1f42d02e4b39c31e4a57b46238aa7",
    "Carcinom": "d4858d40e0f49254fc92a5471eb90114da45742ed7108f6ba4feb468c9ab9c3a",
}
REF_OF = {"GO-A": "srbpso_v3a", "GO-B": "srbpso_v3b", "NO-GO": "srbpso_ipk"}

# the fixed descriptive row sets of section 7 without the SR-BPSO row, which REF takes
ROWS_10_DATASETS = ("random_search", "f500_bpso", "mrmr", "sahu2026", "lasso_cv", "lasso_cv_knn",
                    "lasso_matched", "lasso_matched_knn")
ROWS_7_DATASETS = ("random_search", "bpso", "bgwo", "f500_bpso", "elastic_net", "elastic_net_knn", "mrmr",
                   "sahu2026", "lasso_cv", "lasso_cv_knn", "lasso_matched", "lasso_matched_knn")
CLASSIFIERS = ("svm_linear", "rf")
STUDY_3A = ("random_search", "f500_bpso", "mrmr", "sahu2026", "lasso_cv")
STUDY_3B = ("svm_rfe", "stability_selection", "rf_importance")
STUDY_5 = ("masa_pso", "en_nsga2")
G2_FAMILIES = ("G2 BA", "G2 stability", "G2 size", "G2 BA non-inferiority")

Value = Callable[[str, str, str], float | None]


@dataclass(frozen=True)
class Test:
    """One across-dataset comparison: ``first`` against ``second`` on ``metric``."""

    family: str
    first: str
    second: str
    metric: str
    margin: float | None = None                  # None: two-sided; a number: one-sided non-inferiority


def swarm_comparator(decision: str) -> str:
    """The published swarm method of G2: under the v3 fitness after a GO, the v2 one after a NO-GO."""
    return "sahu2026" if decision == "NO-GO" else "sahu2026_v3"


def families(decision: str) -> dict[str, list[Test]]:
    """Every family of the table in section 7, in its order."""
    if decision not in REF_OF:
        raise ValueError(f"pilot decision {decision!r} is not one of {sorted(REF_OF)}")
    ref, swarm = REF_OF[decision], swarm_comparator(decision)
    fam: dict[str, list[Test]] = {}

    def add(name, comparisons, metrics, margin=None):
        fam[name] = [Test(name, a, b, m, margin) for m in metrics for a, b in comparisons]

    matched = [(ref, c) for c in ("mrmr", "lasso_matched_knn", swarm)]
    add("G2 BA", matched, ["bacc"])
    add("G2 stability", [(ref, c) for c in ("mrmr", "lasso_cv_knn", swarm)], ["stab"])
    add("G2 size", matched, ["size"])
    add("G2 BA non-inferiority", matched, ["bacc"], NI_MARGIN)
    add("Study 2", [("srbpso_ipk", "srbpso"), ("srbpso_ip", "srbpso"), ("srbpso_ipx", "srbpso"),
                    ("srbpso_ipx", "srbpso_ipx_ctl")], ["bacc", "stab"])
    for clf in CLASSIFIERS:
        add(f"Study 3a {clf}", [(ref, c) for c in STUDY_3A], [f"bacc_{clf}"])
    add("Study 3b", [(ref, c) for c in STUDY_3B], ["bacc", "stab"])
    for K in (20, 10):
        full = f"{ref}_K{K}u"
        add(f"Study 4 K={K}", [(full, f"{full}_{arm}") for arm in ("V4", "rt", "soft")], ["bacc", "stab"])
    add("Mutation", [(f"{ref}_K{K}u_V5", f"{ref}_K{K}u") for K in (10, 20)], ["bacc", "stab"], NI_MARGIN)
    add("Study 5", [(ref, c) for c in STUDY_5], ["bacc", "stab"])
    return fam


def log_methods(row: str, ref: str) -> tuple[str, ...]:
    """Methods whose logs a result row needs (Lasso-matched also needs the panel sizes of REF)."""
    if row.startswith("lasso_matched"):
        return ("lasso", ref)
    if row.startswith("lasso_"):
        return ("lasso",)
    return ("elastic_net",) if row == "elastic_net_knn" else (row,)


def run_family(tests: list[Test], value: Value, datasets) -> list[dict]:
    """Compute one Holm family. A test that lacks a value is n/a, not significant, and counts with p = 1."""
    if set(datasets) & set(RNASEQ):
        raise ValueError("RNA-seq cohorts are never part of an across-dataset test")
    rows = []
    for t in tests:
        pairs = {d: (value(d, t.first, t.metric), value(d, t.second, t.metric)) for d in datasets}
        lacking = [d for d, pair in pairs.items() if None in pair]
        row = {"family": t.family, "first": t.first, "second": t.second, "metric": t.metric,
               "test": "two-sided" if t.margin is None else "non-inferiority", "margin": t.margin,
               "n_datasets": len(pairs), "mean_difference": None, "n_used": None, "n_zero": None, "w_plus": None,
               "w_minus": None, "direction": None, "p": None, "status": "ok"}
        if lacking:
            row["status"] = "n/a: no complete value on " + ", ".join(lacking)
        else:
            d = [a - b for a, b in pairs.values()]
            r = exact_wilcoxon(d) if t.margin is None else exact_wilcoxon(d, t.margin, "greater")
            row |= {"mean_difference": float(np.mean(d)), "n_used": r.n_used, "n_zero": r.n_zero,
                    "w_plus": r.w_plus, "w_minus": r.w_minus, "direction": r.direction, "p": r.p}
        rows.append(row)
    adjusted = holm_with_missing([r["p"] for r in rows])
    return [{**r, "p_holm": a, "significant": a is not None and a < ALPHA} for r, a in zip(rows, adjusted)]


def _shown(row: dict, direction: str) -> bool:
    return row["significant"] and row["direction"] == direction


def g2_outcome(results: dict[str, list[dict]], decision: str) -> dict:
    """Outcome P, Q or F of gate G2 with the conditions behind it (section 6)."""
    ba, stab, size, ni = (results[name] for name in G2_FAMILIES)
    checks = {
        "BA higher than mRMR and Lasso": all(_shown(r, "higher") for r in ba[:2]),
        "stability higher than mRMR and Lasso": all(_shown(r, "higher") for r in stab[:2]),
        "BA non-inferior to all three": all(r["significant"] for r in ni),
        "panels smaller than all three": all(_shown(r, "lower") for r in size),
        "stability higher than all three": all(_shown(r, "higher") for r in stab),
    }
    higher_ba, higher_stab, non_inferior, smaller, more_stable = checks.values()
    if decision == "NO-GO":
        outcome = "F"
    elif higher_ba and higher_stab:
        outcome = "P"
    elif non_inferior and (smaller or more_stable):
        outcome = "Q"
    else:
        outcome = "F"
    return {"outcome": outcome, "pilot_decision": decision, "checks": checks}


def _beats(ba: dict, stab: dict) -> bool:
    """Significantly higher on one of the two metrics and not significantly lower on the other."""
    return any(_shown(a, "higher") and not _shown(b, "lower") for a, b in ((ba, stab), (stab, ba)))


def repair_claims(results: list[dict]) -> dict:
    """The two repair claims of section 8 from the family "Study 4 K=20"."""
    by = {(r["second"].rsplit("_", 1)[1], r["metric"]): r for r in results}
    first = _beats(by["rt", "bacc"], by["rt", "stab"])
    second = first and _beats(by["V4", "bacc"], by["V4", "stab"])
    return {"hard_cardinality_repair": {"claim": "Hard-cardinality repair matters", "holds": first},
            "mrmr_operator": {"claim": "The mRMR repair operator matters", "holds": second}}


def mutation_claim(results: list[dict]) -> dict:
    """The mutation rule of section 8: non-inferior without the mutation in all four tests."""
    return {"claim": "The mutation does not help", "holds": all(r["significant"] for r in results)}
