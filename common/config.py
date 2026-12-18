"""Load the fixed experiment configuration (paper Table 3)."""
from __future__ import annotations

import json
from pathlib import Path

# All paths are resolved from the repository root, so commands work from any working directory.
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.json"
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
LOG_DIR = RESULTS_DIR / "logs"
TABLE_DIR = RESULTS_DIR / "tables"
FIGURE_DIR = RESULTS_DIR / "figures"


def campaign_dir(cfg: dict, kind: str) -> Path:
    """Results folder of the config's campaign: ``kind`` is "log", "table" or "figure".

    v1 keeps results/logs, results/tables, results/figures; v2 uses results/logs_v2 etc., so the
    first-submission results are never overwritten.
    """
    default = {"log": "logs", "table": "tables", "figure": "figures"}[kind]
    return RESULTS_DIR / cfg.get(f"{kind}_subdir", default)


def load_config(path: str | Path | None = None) -> dict:
    """Read the experiment settings from a JSON file.

    Args:
        path: config file to read; ``None`` uses ``configs/default.json`` (paper Table 3).

    Returns:
        The parsed configuration as a nested dict (``swarm``, ``fitness``, ``srbpso``, ``cv``, ...).
    """
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as fh:
        return json.load(fh)
