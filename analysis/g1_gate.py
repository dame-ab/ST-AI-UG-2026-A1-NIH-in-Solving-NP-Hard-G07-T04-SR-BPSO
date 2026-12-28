"""Pilot gate G1 (PREREGISTRATION_v3.md, section 6): GO-A, GO-B or NO-GO.

Data: ``srbpso_v3a`` and ``srbpso_v3b`` (v3 pilot folder) and v2 ``srbpso`` (v2 reference folder) on
colon and GLI_85, runs 31-35. Per fold, BA is the logged ``test_bacc`` of the 3-NN and

    gap = (1 - BA) - inner balanced error

where the inner balanced error is ``inner_bal_error`` for the v3 methods and ``inner_cv_error`` for
v2, whose fitness is that same error. Both are averaged over the folds of a run, then over the runs.
A version passes iff

    1. on each dataset, gap(v2) > 0 and gap(version) <= 0.60 * gap(v2);
    2. the mean over the two datasets of BA(version) - BA(v2) is >= 0.02.

Values are rounded to 10 decimals before they are compared. v3-A is chosen if it passes, v3-B only
if v3-A fails and v3-B passes. The CPU-time ratio is reported and is not a criterion.

The script reads JSON logs only. Missing, duplicate, unexpected or damaged runs stop it with exit
status 2 and an error message; no decision is printed or written.

    python -m analysis.g1_gate --v3-dir results/logs_v3_pilot/v3 --v2-dir results/logs_v3_pilot/v2ref \
        --out results/tables_v3_pilot/g1.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

from analysis.metrics import balanced_accuracy

DATASETS = ("colon", "GLI_85")
RUNS = (31, 32, 33, 34, 35)
VERSIONS = ("srbpso_v3a", "srbpso_v3b")      # order of preference
V2_METHOD = "srbpso"
DECISIONS = {"srbpso_v3a": "GO-A", "srbpso_v3b": "GO-B"}
K_OUT = 5                                    # both pilot datasets have at least 5 samples per class
MAX_GAP_RATIO = 0.60
MIN_BA_GAIN = 0.02
DECIMALS = 10
BA_TOLERANCE = 1e-9


class GateInputError(ValueError):
    """The pilot logs are incomplete or inconsistent, so no decision may be made."""


# ---- reading and checking the logs -------------------------------------------------------------
def _number(fold: dict, key: str, path: Path) -> float:
    """A finite number of one fold record; anything else is refused."""
    value = fold.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GateInputError(f"{path}: fold {fold.get('fold')}: {key} is missing or not a finite number")
    return float(value)


def _read_run(path: Path, dataset: str, method: str) -> dict:
    """Read one run log, check it and return its fold means."""
    campaign, inner_key = ("v2", "inner_cv_error") if method == V2_METHOD else ("v3", "inner_bal_error")
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
        folds, found = log["folds"], (log["dataset"], log["method"], log["config"]["campaign"])
        run, sha = log["run"], log["dataset_sha256"]
        numbers = sorted(f["fold"] for f in folds)
        labels = {f["fold"]: list(f["y_test"]) for f in folds}
        recomputed = [balanced_accuracy(f["y_test"], f["y_pred"]) for f in folds]
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        raise GateInputError(f"{path}: unreadable log ({exc!r})") from exc
    if found != (dataset, method, campaign):
        raise GateInputError(f"{path}: dataset, method, campaign are {found}, expected {(dataset, method, campaign)}")
    if numbers != list(range(1, K_OUT + 1)):
        raise GateInputError(f"{path}: folds are {numbers}, expected 1-{K_OUT} once each")
    bacc = [_number(f, "test_bacc", path) for f in folds]
    if any(abs(a - b) > BA_TOLERANCE for a, b in zip(bacc, recomputed)):
        raise GateInputError(f"{path}: test_bacc does not match y_test and y_pred")
    inner = [_number(f, inner_key, path) for f in folds]
    return {"run": run, "path": path, "sha": sha, "labels": labels, "bacc": float(np.mean(bacc)),
            "gap": float(np.mean([(1.0 - b) - e for b, e in zip(bacc, inner)])),
            "time_s": float(np.mean([_number(f, "time_s", path) for f in folds]))}


def load_method(log_dir: Path, dataset: str, method: str) -> dict[int, dict]:
    """{run: fold means} of one method on one dataset; exactly runs 31-35, each once."""
    folder = Path(log_dir) / dataset / method
    if not folder.is_dir():
        raise GateInputError(f"{folder} does not exist")
    runs: dict[int, dict] = {}
    for path in sorted(folder.glob("run_*.json")):
        rec = _read_run(path, dataset, method)
        if rec["run"] in runs:
            raise GateInputError(f"duplicate run {rec['run']}: {runs[rec['run']]['path']} and {path}")
        runs[rec["run"]] = rec
    missing, unexpected = sorted(set(RUNS) - set(runs)), sorted(set(runs) - set(RUNS), key=str)
    if missing or unexpected:
        raise GateInputError(f"{folder}: runs must be exactly {RUNS[0]}-{RUNS[-1]}; "
                             f"missing {missing}, unexpected {unexpected}")
    return runs


def _check_paired(runs: dict[int, dict], ref: dict[int, dict]) -> None:
    """The compared runs must use the same data file and the same outer splits."""
    for q, rec in runs.items():
        for key, what in (("sha", "dataset_sha256"), ("labels", "y_test")):
            if rec[key] != ref[q][key]:
                raise GateInputError(f"{rec['path']}: {what} differs from {ref[q]['path']}")


# ---- the two criteria --------------------------------------------------------------------------
def passes(gap: dict, gap_v2: dict, gain: dict) -> dict:
    """Apply both criteria to {dataset: value} dictionaries."""
    r = lambda x: round(x, DECIMALS)   # noqa: E731
    gap_ok = {d: r(gap_v2[d]) > 0 and r(gap[d]) <= r(MAX_GAP_RATIO * gap_v2[d]) for d in gap_v2}
    mean_gain = float(np.mean([gain[d] for d in gap_v2]))
    gain_ok = r(mean_gain) >= MIN_BA_GAIN
    return {"gap_ok": gap_ok, "mean_ba_gain": mean_gain, "ba_gain_ok": gain_ok,
            "passed": all(gap_ok.values()) and gain_ok}


def evaluate(v3_dir: Path, v2_dir: Path) -> dict:
    """Read the pilot, apply both criteria to both versions and return all numbers and the decision.

    Raises:
        GateInputError: if any run is missing, duplicated, unexpected, damaged or not paired.
    """
    logs = {m: {d: load_method(v2_dir if m == V2_METHOD else v3_dir, d, m) for d in DATASETS}
            for m in (V2_METHOD, *VERSIONS)}
    for m in VERSIONS:
        for d in DATASETS:
            _check_paired(logs[m][d], logs[V2_METHOD][d])
    means = {m: {d: {k: float(np.mean([logs[m][d][q][k] for q in RUNS])) for k in ("bacc", "gap", "time_s")}
                 for d in DATASETS} for m in logs}
    v2 = means[V2_METHOD]
    versions = {}
    for m in VERSIONS:
        result = passes({d: means[m][d]["gap"] for d in DATASETS}, {d: v2[d]["gap"] for d in DATASETS},
                        {d: means[m][d]["bacc"] - v2[d]["bacc"] for d in DATASETS})
        ratio = {d: means[m][d]["time_s"] / v2[d]["time_s"] if v2[d]["time_s"] > 0 else None for d in DATASETS}
        versions[m] = {**result, "time_ratio": ratio}
    decision = next((DECISIONS[m] for m in VERSIONS if versions[m]["passed"]), "NO-GO")
    return {"decision": decision, "runs": list(RUNS), "methods": means, "versions": versions}


# ---- output ------------------------------------------------------------------------------------
def _report(result: dict) -> str:
    """Readable summary; the last line is the decision alone."""
    lines = [f"{'dataset':8s} {'method':11s} {'BA':>8s} {'gap':>8s} {'time/v2':>8s}"]
    for d in DATASETS:
        for m in (V2_METHOD, *VERSIONS):
            row = result["methods"][m][d]
            ratio = 1.0 if m == V2_METHOD else result["versions"][m]["time_ratio"][d]
            shown = "n/a" if ratio is None else f"{ratio:.2f}"
            lines.append(f"{d:8s} {m:11s} {row['bacc']:8.4f} {row['gap']:8.4f} {shown:>8s}")
    for m in VERSIONS:
        v = result["versions"][m]
        gaps = ", ".join(f"{d} {'yes' if ok else 'no'}" for d, ok in v["gap_ok"].items())
        lines.append(f"{m}: gap criterion: {gaps}; mean BA gain {v['mean_ba_gain']:+.4f}: "
                     f"{'yes' if v['ba_gain_ok'] else 'no'}")
    return "\n".join([*lines, result["decision"]])


def main(argv=None) -> int:
    """Command-line entry point; 0 with a decision, 2 (and no decision) if the input is refused."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v3-dir", required=True, type=Path, help="logs of the pilot under the v3 configuration")
    ap.add_argument("--v2-dir", required=True, type=Path, help="logs of the pilot under the v2 configuration")
    ap.add_argument("--out", type=Path, default=None, help="JSON file for the numbers and the decision")
    args = ap.parse_args(argv)
    try:
        if args.out is not None and args.out.exists():
            raise GateInputError(f"{args.out} already exists and is not overwritten")
        result = evaluate(args.v3_dir, args.v2_dir)
    except GateInputError as exc:
        print(f"g1_gate: input refused, nothing decided: {exc}", file=sys.stderr)
        return 2
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
