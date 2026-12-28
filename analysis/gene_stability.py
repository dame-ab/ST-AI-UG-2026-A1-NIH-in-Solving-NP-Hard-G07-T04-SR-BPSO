"""Stability of the genes selected by one method across all runs (Jaccard over every pair of folds).

Per dataset, over all logged outer folds (30 runs x 5 folds, each with a different training part):
    mean_jaccard      mean pairwise Jaccard similarity of the selected-gene sets (0 = disjoint, 1 = identical)
    distinct_genes    number of different genes ever selected
    top genes         the most frequently selected gene indices and the share of folds that chose them
Reads the run logs and writes gene_stability.csv into --out-dir. The v1 table in results/tables is frozen.

    python -m analysis.gene_stability --log-dir results/logs_v3 --methods srbpso_v3a --out-dir results/tables_v3
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter

import numpy as np

from analysis.logs import LogError, load_logs, logged_datasets
from analysis.metrics import jaccard
from analysis.output import OutputError, safe_out_dir
from analysis.stats import CONFIRMATORY_RUNS, write_csv


def stability_rows(logs: dict, datasets, methods, top: int = 5) -> list[dict]:
    """One row per dataset and method that has at least two logged folds."""
    rows = []
    for dataset in datasets:
        for method in methods:
            runs = logs.get((dataset, method), {})
            sets = [frozenset(f["selected"]) for q in sorted(runs) if q in CONFIRMATORY_RUNS
                    for f in runs[q]["folds"]]
            if len(sets) < 2:
                continue
            freq = Counter(g for s in sets for g in s)
            rows.append({
                "dataset": dataset, "method": method, "folds": len(sets),
                "mean_size": float(np.mean([len(s) for s in sets])),
                "mean_jaccard": jaccard(sets), "distinct_genes": len(freq),
                "top_genes": ";".join(f"{g}:{c / len(sets):.2f}" for g, c in freq.most_common(top)),
            })
    return rows


def main(argv=None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", nargs="+", required=True, help="one or more log folders, read together")
    ap.add_argument("--out-dir", required=True, help="folder for gene_stability.csv (never a frozen one)")
    ap.add_argument("--datasets", nargs="+", default=None, help="default: every logged dataset")
    ap.add_argument("--methods", nargs="+", default=["srbpso"])
    args = ap.parse_args(argv)
    try:
        out_dir = safe_out_dir(args.out_dir, args.log_dir)
        logs = load_logs(args.log_dir,
                         only=lambda d, m: m in args.methods and (not args.datasets or d in args.datasets))
    except (OutputError, LogError) as exc:
        print(f"gene_stability: nothing written: {exc}", file=sys.stderr)
        return 2
    rows = stability_rows(logs, args.datasets or logged_datasets(logs), args.methods)
    if not rows:
        print("gene_stability: nothing written: no logs of these datasets and methods", file=sys.stderr)
        return 2
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "gene_stability.csv", rows)
    for r in rows:
        print(f"{r['dataset']:12s} {r['method']:14s} size {r['mean_size']:5.1f}  mean Jaccard {r['mean_jaccard']:.3f}"
              f"  distinct genes {r['distinct_genes']:5d}  top (gene:share) {r['top_genes']}")
    print(f"written to {out_dir / 'gene_stability.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
