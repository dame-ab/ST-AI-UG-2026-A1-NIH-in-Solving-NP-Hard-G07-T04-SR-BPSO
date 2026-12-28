"""Second, independent implementation of pilot gate G1 (PREREGISTRATION_v3.md, sections 2, 6 and 11).

It shares no code with the first script and uses the standard library only. Balanced accuracy is
recomputed from the logged test labels and predictions, and all averages are exact fractions; values
are rounded only where section 6 says so, just before a comparison.

    python tools/check_g1_independent.py --v3-dir DIR --v2-dir DIR [--g1-json FILE]

Expected files: DIR/<dataset>/<method>/run_<q>.json. Nothing is written.
Exit status: 0 decision made (and equal to the one in --g1-json, if given); 1 the two decisions differ;
2 the input is incomplete or inconsistent, no decision.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

RUNS = (31, 32, 33, 34, 35)
N_FOLDS = 5
V2, V3A, V3B = "srbpso", "srbpso_v3a", "srbpso_v3b"
MAX_GAP_RATIO = Fraction(60, 100)
MIN_BA_GAIN = Fraction(2, 100)
DECIMALS = 10
TOLERANCE = 1e-9                         # between a logged value and the same value recomputed here
DECISIONS = ("GO-A", "GO-B", "NO-GO")
SHARED_CONFIG = ("swarm", "fitness", "srbpso", "cv")     # global settings, equal in v2 and v3

# Section 5: file hash, number of samples, size of the smallest class
DATASETS = {
    "colon": ("ffcdeba03eb67cec403fa1dc9f827c22a6e2c57786bf3e01dfe1b4b3e25e0a2f", 62, 22),
    "GLI_85": ("c1170b0b7ef8dc8e5d4982deb179da81035c766a5c2b74aff55270d65007b57a", 85, 26),
}
# Sections 1 and 2: settings of the two new versions, checked in the logged effective_config
V3_SETTINGS = {("fitness", "alpha"): 0.9, ("fitness", "loss"): "brier", ("fitness", "size_norm"): "K_max",
               ("cv", "K_in_repeats"): 3, ("srbpso", "K_max"): 50, ("srbpso", "final"): "consensus",
               ("srbpso", "prior_scope"): "inner_folds"}


class InputError(Exception):
    """The logs do not allow a decision."""


def require(condition, message):
    if not condition:
        raise InputError(message)


# ---- reading and checking ------------------------------------------------------------------------
def read_json(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise InputError(f"{path}: cannot be read ({err})") from err
    require(isinstance(data, dict), f"{path}: not a JSON object")
    return data


def number(record, key, where):
    """A finite number between 0 and 1 (every error and accuracy of the gate lies there)."""
    value = record.get(key)
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value),
            f"{where}: {key} is missing or not a finite number")
    require(-TOLERANCE <= value <= 1 + TOLERANCE, f"{where}: {key} = {value} is outside [0, 1]")
    return value


def labels(record, key, where):
    value = record.get(key)
    require(isinstance(value, list) and value and all(type(v) is int for v in value),
            f"{where}: {key} is not a non-empty list of class labels")
    return value


def balanced_accuracy(y_true, y_pred):
    """Mean recall over the classes present in ``y_true``, as an exact fraction."""
    total = Counter(y_true)
    hits = Counter(t for t, p in zip(y_true, y_pred) if t == p)
    return sum(Fraction(hits[c], n) for c, n in total.items()) / len(total)


def check_fold(record, method, where):
    """{y_test, ba, gap} of one outer fold."""
    truth, predicted = labels(record, "y_test", where), labels(record, "y_pred", where)
    require(len(truth) == len(predicted) == record.get("n_test", len(truth)),
            f"{where}: y_test, y_pred and n_test have different lengths")
    ba = balanced_accuracy(truth, predicted)
    require(abs(number(record, "test_bacc", where) - ba) <= TOLERANCE,
            f"{where}: test_bacc does not match the logged predictions ({float(ba)})")
    inner = number(record, "inner_cv_error" if method == V2 else "inner_bal_error", where)
    if method == V2 and "inner_bal_error" in record:                     # equal by section 1
        require(abs(number(record, "inner_bal_error", where) - inner) <= TOLERANCE,
                f"{where}: inner_bal_error and inner_cv_error differ in a v2 log")
    return {"y_test": truth, "ba": ba, "gap": (1 - ba) - Fraction(inner)}


def check_config(log, method, where):
    config = log.get("config")
    campaign = "v2" if method == V2 else "v3"
    require(isinstance(config, dict) and config.get("campaign") == campaign,
            f"{where}: not a log of configuration {campaign}")
    environment = log.get("environment")
    require(not (isinstance(environment, dict) and environment.get("git_dirty")),
            f"{where}: made with uncommitted code")
    if method == V2 or "effective_config" not in log:
        return
    effective = log["effective_config"]
    for (group, key), wanted in V3_SETTINGS.items():
        settings = effective.get(group) if isinstance(effective, dict) else None
        found = settings.get(key) if isinstance(settings, dict) else None
        require(found == wanted, f"{where}: effective {group}.{key} is {found!r}, not {wanted!r}")
    pool = effective["srbpso"].get("search_pool")
    size = pool.get("M") if isinstance(pool, dict) else None
    require(size == (500 if method == V3B else None), f"{where}: wrong gene pool {pool!r}")


def check_log(path, dataset, method):
    """Checked content of one run log."""
    log, where = read_json(path), str(path)
    sha, n_samples, smallest = DATASETS[dataset]
    require(log.get("dataset") == dataset and log.get("method") == method,
            f"{where}: belongs to {log.get('dataset')}/{log.get('method')}")
    run = log.get("run")
    require(type(run) is int and run in RUNS, f"{where}: run {run!r} is outside 31-35")
    require(path.stem == f"run_{run:02d}", f"{where}: file name does not fit run {run} (copy?)")
    check_config(log, method, where)
    require(log.get("dataset_sha256") == sha, f"{where}: made with another data file")
    records = log.get("folds")
    require(isinstance(records, list) and all(isinstance(r, dict) for r in records), f"{where}: no folds")
    numbers = [r.get("fold") for r in records]
    require(all(type(n) is int for n in numbers) and sorted(numbers) == list(range(1, N_FOLDS + 1))
            and log.get("K_out", N_FOLDS) == N_FOLDS, f"{where}: folds {numbers} instead of 1-{N_FOLDS}")
    folds = {r["fold"]: check_fold(r, method, f"{where}, fold {r['fold']}") for r in records}
    sizes = Counter(label for fold in folds.values() for label in fold["y_test"])
    require(sum(sizes.values()) == n_samples and min(sizes.values()) == smallest,
            f"{where}: the test folds do not contain every sample once")
    summary = log.get("summary")
    if isinstance(summary, dict) and "test_bacc" in summary:
        require(abs(number(summary, "test_bacc", where) - mean(f["ba"] for f in folds.values())) <= TOLERANCE,
                f"{where}: summary test_bacc does not match the folds")
    return {"run": run, "folds": folds, "config": {k: log["config"].get(k) for k in SHARED_CONFIG},
            "seconds": seconds(records), "has_effective": "effective_config" in log,
            "commit": (log.get("environment") or {}).get("git_commit")}


def seconds(records):
    """Search time of a run, or None; it is reported and never part of the decision."""
    times = [r.get("time_s") for r in records]
    usable = all(type(t) in (int, float) and math.isfinite(t) for t in times)
    return math.fsum(times) if usable else None


def load_runs(root, dataset, method):
    """{run: log} of one method on one dataset; exactly runs 31-35."""
    folder = Path(root) / dataset / method
    runs = {}
    for path in sorted(folder.rglob("*.json")):
        log = check_log(path, dataset, method)
        require(log["run"] not in runs, f"{path}: run {log['run']} exists twice")
        runs[log["run"]] = log
    missing = [q for q in RUNS if q not in runs]
    require(not missing, f"{folder}: missing runs {missing}")
    return runs


def load_pilot(v3_dir, v2_dir):
    """{(dataset, method): {run: log}}, checked across methods."""
    pilot = {(d, m): load_runs(v2_dir if m == V2 else v3_dir, d, m)
             for d in DATASETS for m in (V2, V3A, V3B)}
    config = pilot[("colon", V2)][RUNS[0]]["config"]
    for (dataset, method), runs in pilot.items():
        for q, log in runs.items():
            where = f"{dataset}/{method} run {q}"
            require(log["config"] == config, f"{where}: other global settings than the first v2 log")
            for f, fold in log["folds"].items():
                require(fold["y_test"] == pilot[(dataset, V2)][q]["folds"][f]["y_test"],
                        f"{where} fold {f}: other test fold than v2")
    return pilot


# ---- the gate ------------------------------------------------------------------------------------
def mean(values):
    values = list(values)
    return sum(values) / Fraction(len(values))


def rounded(value):
    return round(Fraction(value), DECIMALS)


def dataset_value(runs, key):
    """Mean over the folds of each run, then over the runs."""
    return mean(mean(fold[key] for fold in log["folds"].values()) for log in runs.values())


def passes(version, ba, gap):
    """Both criteria of gate G1 for one version."""
    gap_ok = all(rounded(gap[d, V2]) > 0
                 and rounded(gap[d, version]) <= rounded(MAX_GAP_RATIO * gap[d, V2]) for d in DATASETS)
    gain = mean(ba[d, version] - ba[d, V2] for d in DATASETS)
    return gap_ok, rounded(gain) >= MIN_BA_GAIN, gain


def time_ratio(pilot, dataset, version):
    new, old = ([log["seconds"] for log in pilot[dataset, m].values()] for m in (version, V2))
    if None in new or None in old or sum(old) <= 0:
        return "n/a"
    return f"{sum(new) / sum(old):.2f}"


def evaluate(pilot):
    """(decision, report lines)."""
    ba = {key: dataset_value(runs, "ba") for key, runs in pilot.items()}
    gap = {key: dataset_value(runs, "gap") for key, runs in pilot.items()}
    lines = [f"{'dataset':8s} {'method':11s} {'BA':>13s} {'gap':>13s} {'0.60*v2 gap':>13s} {'time/v2':>8s}"]
    for d, m in pilot:
        limit, ratio = ("", "") if m == V2 else (f"{float(MAX_GAP_RATIO * gap[d, V2]):.10f}",
                                                 time_ratio(pilot, d, m))
        lines.append(f"{d:8s} {m:11s} {float(ba[d, m]):13.10f} {float(gap[d, m]):13.10f} {limit:>13s} {ratio:>8s}")
    passed = {}
    for m in (V3A, V3B):
        gap_ok, ba_ok, gain = passes(m, ba, gap)
        passed[m] = gap_ok and ba_ok
        lines.append(f"{m}: gap criterion {'met' if gap_ok else 'not met'}; mean BA gain {float(gain):+.10f} "
                     f"(needs 0.02) {'met' if ba_ok else 'not met'}")
    logs = [log for runs in pilot.values() for log in runs.values()]
    lines.append("commits: " + ", ".join(sorted({str(log["commit"]) for log in logs})))
    if not all(log["has_effective"] for (_, m), runs in pilot.items() if m != V2 for log in runs.values()):
        lines.append("NOTE: some v3 logs have no effective_config; their method settings were not checked")
    return "GO-A" if passed[V3A] else "GO-B" if passed[V3B] else "NO-GO", lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--v3-dir", required=True, help="logs of srbpso_v3a and srbpso_v3b, runs 31-35")
    parser.add_argument("--v2-dir", required=True, help="logs of the v2 reference srbpso, runs 31-35")
    parser.add_argument("--g1-json", help="output of the first script; its decision is compared")
    args = parser.parse_args(argv)
    try:
        decision, lines = evaluate(load_pilot(args.v3_dir, args.v2_dir))
        other = None
        if args.g1_json is not None:
            other = read_json(args.g1_json).get("decision")
            require(other in DECISIONS, f"{args.g1_json}: no valid decision")
    except InputError as err:
        print(f"ERROR, no decision: {err}", file=sys.stderr)
        return 2
    print("\n".join(lines))
    if other is not None:
        print(f"first script: {other}; the two scripts {'AGREE' if other == decision else 'DISAGREE'}")
    print(decision)
    return 0 if other in (None, decision) else 1


if __name__ == "__main__":
    sys.exit(main())
