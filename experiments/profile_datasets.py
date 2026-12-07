"""Download the five benchmarks and regenerate paper Table 4 from the files.

    python -m experiments.profile_datasets

Writes results/tables/datasets.csv and results/tables/datasets.tex. K_in is computed exactly:
the smallest number of inner folds over every outer fold of runs q = 1..30.
"""
from __future__ import annotations

import csv

import numpy as np

from common.config import TABLE_DIR, load_config
from common.cv import inner_splits, outer_splits
from common.data import DATASETS, download, load_dataset, profile


def main() -> None:
    """Profile every dataset and write the CSV and LaTeX versions of Table 4."""
    cfg = load_config()
    rows = []
    for name in DATASETS:
        download(name)
        ds = load_dataset(name)
        row = profile(ds, cfg["cv"]["K_out_max"])
        k_in = set()
        for q in range(1, cfg["runs"] + 1):
            for tr, _ in outer_splits(ds.y, q, cfg["cv"]["K_out_max"]):
                k_in.add(len(inner_splits(ds.y[tr], q, cfg["cv"]["K_in_max"])))
        row["K_in"] = min(k_in) if len(k_in) == 1 else f"{min(k_in)}-{max(k_in)}"
        rows.append(row)
        print(row)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLE_DIR / "datasets.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    lines = [r"\begin{tabular}{lrrrlrccl}", r"\toprule",
             r"Dataset & $n$ & $N$ & $C$ & Class sizes $n_c$ & IR & $K_{\mathrm{out}}$ & $K_{\mathrm{in}}$ & Range \\",
             r"\midrule"]
    for r in rows:
        lines.append(f"{r['dataset'].replace('_', chr(92) + '_')} & {r['n']} & {r['N']:,} & {r['C']} & "
                     f"{r['class_sizes']} & {r['IR']:.2f} & {r['K_out']} & {r['K_in']} & "
                     f"$[{r['min']:.4g}, {r['max']:.4g}]$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLE_DIR / "datasets.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {TABLE_DIR / 'datasets.csv'} and datasets.tex")


if __name__ == "__main__":
    main()
