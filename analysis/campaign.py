"""Strict reading of campaign logs for the confirmatory tests (PREREGISTRATION_v3.md, sections 6 and 7).

``load_campaign`` refuses damaged, duplicated or inconsistent logs and runs outside 1-30.
``missing_runs`` lists what is not there yet. ``Values`` turns the logs into one value per dataset,
row and metric: the mean over runs 1-30, or None if a run is missing or undefined. Nothing is imputed.
"""
from __future__ import annotations

import math
import sys
from collections import Counter
from functools import cache

import numpy as np

from analysis.logs import LogError, load_logs, per_run_values
from analysis.metrics import balanced_accuracy
from analysis.prereg import K_OUT, RUNS, SHA256
from common.config import ROOT, load_config
from common.provenance import commit_problem, preregistration_commit
from experiments.methods import METHODS, config_problem

CURVES = ("curve", "size_curve", "mean_size_curve")
TOLERANCE = 1e-9


class CampaignError(ValueError):
    """The logs are damaged, inconsistent or incomplete, so nothing may be decided from them."""


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def fold_problems(fold: dict) -> list[str]:
    """What is wrong with one fold record (empty list: nothing)."""
    out = []
    pairs = [("test_bacc", "y_pred")] + ([("test_bacc_knn", "y_pred_knn")] if "test_bacc_knn" in fold else [])
    for key, pred in pairs:
        if not _finite(fold.get(key)) or not 0 <= fold[key] <= 1:
            out.append(f"{key} is missing or not a number in [0, 1]")
        elif fold.get("y_test") is not None and fold.get(pred) is not None:
            if len(fold["y_test"]) != len(fold[pred]) or \
                    abs(balanced_accuracy(fold["y_test"], fold[pred]) - fold[key]) > TOLERANCE:
                out.append(f"{key} does not match y_test and {pred}")
    if not isinstance(fold.get("selected"), list) or len(set(fold["selected"])) != fold.get("n_selected"):
        out.append("n_selected does not match the selected genes")
    if not all(_finite(fold.get(k)) and fold[k] > 0 for k in ("n_train", "n_test")):
        out.append("n_train or n_test is missing")
    return out


def log_problems(log: dict, k_out: int | None = None) -> list[str]:
    """What is wrong with one run log; ``k_out`` defaults to the number of folds stated in the log."""
    try:
        numbers = sorted(f["fold"] for f in log["folds"])
        expected = list(range(1, (k_out or log["K_out"]) + 1))
        if numbers != expected:
            return [f"folds are {numbers}, expected {expected}"]
        out = [f"fold {f['fold']}: {p}" for f in log["folds"] for p in fold_problems(f)]
        return out if _finite(log.get("n_genes")) else [*out, "n_genes is missing"]
    except (KeyError, TypeError, AttributeError, ValueError, IndexError) as exc:
        return [f"malformed log ({exc!r})"]


def _check_same_folds(logs: dict) -> None:
    """All methods of a dataset must use the same data file and the same outer test folds."""
    first: dict[tuple, tuple] = {}
    for (d, m), runs in logs.items():
        for q, log in runs.items():
            facts = {("dataset_sha256",): log.get("dataset_sha256"), ("n_genes",): log["n_genes"]}
            for f in log["folds"]:
                facts["n_train and n_test", q, f["fold"]] = (f["n_train"], f["n_test"])
                if f.get("y_test") is not None:
                    facts["y_test", q, f["fold"]] = f["y_test"]
            for key, fact in facts.items():
                other, value = first.setdefault((d, *key), (m, fact))
                if value != fact:
                    raise CampaignError(f"{d}/{m} run {q}: {key[0]} differs from {other}")


@cache
def _prereg_and_config() -> tuple[str, dict]:
    return preregistration_commit(), load_config(ROOT / "configs" / "v3.json")


def check_provenance(logs: dict) -> list[str]:
    """Refuse v3 logs that cannot be traced to committed code and the registered settings.

    A log of campaign v3 needs a commit that descends from the pre-registration commit, no uncommitted
    changes, and the ``effective_config`` that configs/v3.json and the method registry give. Logs of v2
    have none of these fields and are only counted.

    Returns:
        One line per code and library version, with the number of runs, for the report.

    Raises:
        CampaignError: naming the first runs that are refused and how many there are.
    """
    versions, problems, verdict = Counter(), [], {}
    for (d, m), runs in logs.items():
        for q, log in runs.items():
            env, is_v3 = log.get("environment", {}), log.get("config", {}).get("campaign") == "v3"
            commit = env.get("git_commit")
            libraries = ", ".join(f"{k} {env.get(k, '?')}" for k in ("numpy", "scipy", "sklearn"))
            versions[f"campaign {'v3' if is_v3 else 'v2 or older'}, commit {commit}, {libraries}"] += 1
            if not is_v3:
                continue
            try:
                prereg, cfg = _prereg_and_config()
            except ValueError as exc:
                raise CampaignError(f"the commits of the v3 logs cannot be checked: {exc}") from exc
            if commit not in verdict:
                verdict[commit] = commit_problem(commit, prereg)
            problem = verdict[commit] or config_problem(log, cfg)
            if env.get("git_dirty") is not False:
                problem = "made with uncommitted or unknown code (git_dirty is not false)"
            if problem:
                problems.append(f"{d}/{m} run {q}: {problem}")
    if problems:
        raise CampaignError(f"{len(problems)} run(s) refused:\n  " + "\n  ".join(problems[:10]))
    return [f"{n} runs: {version}" for version, n in sorted(versions.items())]


def load_campaign(log_dirs, pairs) -> dict[tuple[str, str], dict[int, dict]]:
    """Read the (dataset, method) ``pairs`` from one or several folders and check every run.

    Raises:
        CampaignError: on a duplicate, unreadable, damaged or misplaced log, a run outside 1-30, a data
            file that is not the pre-registered one, a new arm (registry group "exp") that was not run
            under the v3 configuration, methods that do not share their test folds, or a v3 log that
            ``check_provenance`` refuses. The code and library versions are listed on stderr.
    """
    wanted = set(pairs)
    try:
        logs = load_logs(log_dirs, only=lambda d, m: (d, m) in wanted, drop=CURVES)
    except LogError as exc:
        raise CampaignError(str(exc)) from exc
    for (d, m), runs in logs.items():
        for q, log in runs.items():
            problems = log_problems(log, K_OUT)
            if q not in RUNS:
                problems.append("the run is outside 1-30")
            if d in SHA256 and log.get("dataset_sha256") != SHA256[d]:
                problems.append("dataset_sha256 is not the pre-registered data file")
            is_new = m not in METHODS or METHODS[m].group == "exp"
            if is_new and log.get("config", {}).get("campaign") != "v3":
                problems.append("a new method must come from campaign v3")
            if problems:
                raise CampaignError(f"{d}/{m} run {q}: " + "; ".join(problems[:3]))
    _check_same_folds(logs)
    print("logs merged from:", *check_provenance(logs), sep="\n  ", file=sys.stderr)
    return logs


def missing_runs(logs: dict, pairs) -> dict[tuple[str, str], list[int]]:
    """{(dataset, method): [runs of 1-30 without a log]} for the pairs that are not complete."""
    lacking = {p: [q for q in RUNS if q not in logs.get(p, {})] for p in sorted(set(pairs))}
    return {p: runs for p, runs in lacking.items() if runs}


class Values:
    """value(dataset, row, metric): the mean over runs 1-30, or None if any run lacks a value."""

    def __init__(self, logs: dict, datasets, ref: str, reclassified: dict | None = None):
        self.logs, self.ref = logs, ref
        self.rows = {d: per_run_values(logs, d, ref) for d in datasets}
        self._reclassified = reclassified or {}

    def runs(self, dataset: str, row: str, metric: str) -> dict[int, float] | None:
        """{run: value} of runs 1-30, or None if one is missing or undefined."""
        if metric.startswith("bacc_"):                       # SVM / RF on the logged panel
            method = "lasso" if row == "lasso_cv" else row
            found = self._reclassified.get((dataset, method, metric.removeprefix("bacc_")), {})
        else:
            found = {q: r[metric] for q, r in self.rows.get(dataset, {}).get(row, {}).items()}
        values = {q: found.get(q, math.nan) for q in RUNS}
        return values if all(math.isfinite(v) for v in values.values()) else None

    def __call__(self, dataset: str, row: str, metric: str) -> float | None:
        values = self.runs(dataset, row, metric)
        return None if values is None else float(np.mean(list(values.values())))
