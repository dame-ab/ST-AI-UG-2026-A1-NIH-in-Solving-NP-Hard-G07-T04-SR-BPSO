"""Generalisation gap (PREREGISTRATION_v3.md, section 6): outer test error minus inner error.

    gap = (1 - test BA) - balanced 3-NN error of the final panel on repeat 1 of the inner split

averaged over the folds of a run, then over runs 1-30. The inner error is ``inner_bal_error``; v2 logs do
not have it, and there ``inner_cv_error`` is the same number. A v3 log without ``inner_bal_error`` is
refused, because its ``inner_cv_error`` can be a Brier score. The arms ``srbpso_ipx`` and
``srbpso_ipx_ctl`` use inner folds of their own, which the column ``inner_error_from`` says.
Reads the run logs and writes generalisation_gap.csv into --out-dir. The v1 table in results/tables,
which used plain accuracy, is frozen.

    python -m analysis.generalisation_gap --log-dir results/logs_v3 --methods srbpso_v3a --out-dir results/tables_v3
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from analysis.logs import LogError, load_logs, logged_datasets
from analysis.output import OutputError, safe_out_dir
from analysis.stats import CONFIRMATORY_RUNS, write_csv

METHODS = ["srbpso", "random_search", "bpso", "bgwo", "f500_bpso"]
OWN_FOLDS = ("srbpso_ipx", "srbpso_ipx_ctl")


def fold_errors(log: dict, fold: dict) -> tuple[float, float, str]:
    """(inner error, test error, where the inner error comes from) of one fold."""
    where = f"{log['dataset']}/{log['method']} run {log['run']} fold {fold['fold']}"
    source = "inner_bal_error"
    if fold.get(source) is None:
        if log.get("config", {}).get("campaign") != "v2":
            raise LogError(f"{where}: inner_bal_error is missing")
        source = "inner_cv_error"
    if fold.get(source) is None or fold.get("test_bacc") is None:
        raise LogError(f"{where}: {source} or test_bacc is missing")
    return fold[source], 1.0 - fold["test_bacc"], source


def gap_rows(logs: dict, datasets, methods, runs=CONFIRMATORY_RUNS) -> list[dict]:
    """One row per dataset and method that has logs."""
    rows = []
    for dataset in datasets:
        for method in methods:
            used = [log for q, log in sorted(logs.get((dataset, method), {}).items()) if q in runs]
            if not used:
                continue
            folds = [[fold_errors(log, f) for f in log["folds"]] for log in used]
            inner, test = (float(np.mean([np.mean([f[i] for f in run]) for run in folds])) for i in (0, 1))
            source = " / ".join(sorted({f[2] for run in folds for f in run}))
            rows.append({"dataset": dataset, "method": method, "runs": len(used),
                         "folds": sum(len(run) for run in folds), "inner_balanced_error": inner,
                         "test_balanced_error": test, "gap": test - inner,
                         "inner_error_from": source + (" (own inner folds)" if method in OWN_FOLDS else "")})
    return rows


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", nargs="+", required=True, help="one or more log folders, read together")
    ap.add_argument("--out-dir", required=True, help="folder for generalisation_gap.csv (never a frozen one)")
    ap.add_argument("--datasets", nargs="+", default=None, help="default: every logged dataset")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--pilot", action="store_true", help="use the pilot runs 31-35 instead of runs 1-30")
    args = ap.parse_args(argv)
    try:
        out_dir = safe_out_dir(args.out_dir, args.log_dir)
        logs = load_logs(args.log_dir,
                         only=lambda d, m: m in args.methods and (not args.datasets or d in args.datasets))
        rows = gap_rows(logs, args.datasets or logged_datasets(logs), args.methods,
                        range(31, 36) if args.pilot else CONFIRMATORY_RUNS)
        if not rows:
            raise LogError("no logs of these datasets, methods and runs")
    except (OutputError, LogError) as exc:
        print(f"generalisation_gap: nothing written: {exc}", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "generalisation_gap.csv", rows)
    for r in rows:
        print(f"{r['dataset']:12s} {r['method']:14s} inner {r['inner_balanced_error']:.4f}  "
              f"test {r['test_balanced_error']:.4f}  gap {r['gap']:+.4f}  ({r['folds']} folds)")
    print(f"written to {out_dir / 'generalisation_gap.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
