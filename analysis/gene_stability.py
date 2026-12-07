"""Stability of the genes selected by SR-BPSO across the 30 runs.

Per dataset, over all logged outer folds (30 runs x 5 folds, each with a different training part):
    mean_jaccard      mean pairwise Jaccard similarity of the selected-gene sets (0 = disjoint, 1 = identical)
    distinct_genes    number of different genes ever selected
    top genes         the most frequently selected gene indices and the share of folds that chose them
Read-only: it only reads results/logs and writes results/tables/gene_stability.csv.

    python -m analysis.gene_stability
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from common.config import LOG_DIR, TABLE_DIR
from common.data import DATASETS


def stability_rows(method: str = "srbpso", log_dir: Path = LOG_DIR, top: int = 5) -> list[dict]:
    rows = []
    for dataset in DATASETS:
        sets = []
        for path in sorted((Path(log_dir) / dataset / method).glob("run_*.json")):
            sets += [frozenset(f["selected"]) for f in json.loads(path.read_text(encoding="utf-8"))["folds"]]
        if len(sets) < 2:
            continue
        jac = [len(a & b) / len(a | b) for a, b in combinations(sets, 2)]
        freq = Counter(g for s in sets for g in s)
        rows.append({
            "dataset": dataset, "method": method, "folds": len(sets),
            "mean_size": float(np.mean([len(s) for s in sets])),
            "mean_jaccard": float(np.mean(jac)), "distinct_genes": len(freq),
            "top_genes": ";".join(f"{g}:{c / len(sets):.2f}" for g, c in freq.most_common(top)),
        })
    return rows


def main() -> int:
    rows = stability_rows()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    out = TABLE_DIR / "gene_stability.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(f"{r['dataset']:12s} size {r['mean_size']:5.1f}  mean Jaccard {r['mean_jaccard']:.3f}  "
              f"distinct genes {r['distinct_genes']:5d}  top (gene:share) {r['top_genes']}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
