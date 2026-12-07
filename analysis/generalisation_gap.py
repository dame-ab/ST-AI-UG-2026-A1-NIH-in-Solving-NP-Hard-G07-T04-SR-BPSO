"""Generalisation gap: inner-CV error the search minimises versus error on the held-out outer fold.

For every metaheuristic and dataset, the mean over all logged outer folds (30 runs x 5 folds) of
    inner_cv_error   the 3-fold inner-CV error of the returned mask (what the optimiser drove down)
    test_error       1 - test accuracy of 3-NN on the outer test fold (never seen by the search)
and their difference. Read-only: it only reads results/logs and writes results/tables/generalisation_gap.csv.

    python -m analysis.generalisation_gap
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from common.config import LOG_DIR, TABLE_DIR
from common.data import DATASETS

METHODS = ["srbpso", "random_search", "bpso", "bgwo", "f500_bpso"]


def gap_rows(log_dir: Path = LOG_DIR) -> list[dict]:
    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            inner, test = [], []
            for path in sorted((Path(log_dir) / dataset / method).glob("run_*.json")):
                for fold in json.loads(path.read_text(encoding="utf-8"))["folds"]:
                    inner.append(fold["inner_cv_error"])
                    test.append(1.0 - fold["test_acc"])
            if not inner:
                continue
            rows.append({"dataset": dataset, "method": method, "folds": len(inner),
                         "inner_cv_error": float(np.mean(inner)), "test_error": float(np.mean(test)),
                         "gap": float(np.mean(test) - np.mean(inner))})
    return rows


def main() -> int:
    rows = gap_rows()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLE_DIR / "generalisation_gap.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['dataset']:12s} {r['method']:14s} inner {r['inner_cv_error']:.4f}  "
              f"test {r['test_error']:.4f}  gap {r['gap']:+.4f}  ({r['folds']} folds)")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
