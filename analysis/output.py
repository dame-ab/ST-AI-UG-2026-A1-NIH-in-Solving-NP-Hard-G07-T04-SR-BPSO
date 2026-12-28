"""Guard of the output folder: no analysis script may write into a frozen v1/v2 result folder."""
from __future__ import annotations

from pathlib import Path

from common.config import RESULTS_DIR

FROZEN = tuple(RESULTS_DIR / name for name in ("logs", "tables", "figures", "logs_v2", "tables_v2", "figures_v2"))


class OutputError(ValueError):
    """The requested output folder must not be written to."""


def safe_out_dir(path: str | Path, log_dirs=()) -> Path:
    """``path`` if it may be written to (the folder is not created here).

    Raises:
        OutputError: if it is results/ itself, a frozen folder or inside one (symbolic links are
            followed), or one of ``log_dirs`` or inside one.
    """
    out = Path(path).resolve()
    if out == RESULTS_DIR.resolve():
        raise OutputError(f"{path} holds the frozen v1/v2 results; give a new folder")
    for folders, what in ((FROZEN, "a frozen v1/v2 folder"), (map(Path, log_dirs), "a log folder of this call")):
        for folder in (f.resolve() for f in folders):
            if out == folder or folder in out.parents:
                raise OutputError(f"{path} is (inside) {what} and is never written to")
    return Path(path)
