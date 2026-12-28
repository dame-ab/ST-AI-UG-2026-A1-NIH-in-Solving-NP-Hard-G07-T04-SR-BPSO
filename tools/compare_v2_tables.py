"""Check that regenerated statistics tables reproduce the frozen v2 tables.

Usage: env/bin/python tools/compare_v2_tables.py <dir>

Compares <dir>/<name>.csv with results/tables_v2/<name>.csv for every name in TABLES, row by row,
as strings, on the v2 columns only. New columns and new files in <dir> are ignored, and the label
"redundancy phase" is read as "redundancy term". Prints True if everything matches; otherwise
prints the first mismatch and False (exit status 1). Writes nothing.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

V2_DIR = Path(__file__).resolve().parent.parent / "results" / "tables_v2"
TABLES = ("per_run", "comparison", "ablation", "wtl", "sparsity_ablation", "friedman")
OLD_LABEL, NEW_LABEL = "redundancy phase", "redundancy term"


def read_table(path: Path) -> tuple[list[str], list[dict]]:
    """Return the column names and the rows of a CSV file, as strings."""
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def normalise(cell: str | None) -> str | None:
    return None if cell is None else cell.replace(OLD_LABEL, NEW_LABEL)


def first_mismatch(name: str, new_dir: Path) -> str | None:
    """Describe the first difference in table `name`, or return None if the v2 columns match."""
    new_path = new_dir / f"{name}.csv"
    if not new_path.is_file():
        return f"{name}: {new_path} not found"
    v2_columns, v2_rows = read_table(V2_DIR / f"{name}.csv")
    new_columns, new_rows = read_table(new_path)
    missing = [column for column in v2_columns if column not in new_columns]
    if missing:
        return f"{name}: missing v2 columns {missing}"
    if len(set(new_columns)) != len(new_columns):
        return f"{name}: duplicate column names in {new_path}"
    for line, (old, new) in enumerate(zip(v2_rows, new_rows), start=1):
        if None in new:
            return f"{name}: data row {line} has more cells than the header"
        for column in v2_columns:
            if normalise(old[column]) != normalise(new[column]):
                return f"{name}: data row {line}, column {column}: v2 {old[column]!r}, new {new[column]!r}"
    if len(v2_rows) != len(new_rows):
        return f"{name}: v2 has {len(v2_rows)} rows, new has {len(new_rows)}"
    return None


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0].startswith("-"):
        print(__doc__, file=sys.stderr)
        return 2
    new_dir = Path(argv[0])
    for name in TABLES:
        mismatch = first_mismatch(name, new_dir)
        if mismatch is not None:
            print(mismatch)
            print(False)
            return 1
    print(True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
