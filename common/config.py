"""Load the fixed experiment configuration (paper Table 3)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = ROOT / "configs" / "default.json"
DATA_DIR = ROOT / "data" / "raw"
RESULTS_DIR = ROOT / "results"
LOG_DIR = RESULTS_DIR / "logs"
TABLE_DIR = RESULTS_DIR / "tables"
FIGURE_DIR = RESULTS_DIR / "figures"


def load_config(path: str | Path | None = None) -> dict:
    with open(path or DEFAULT_CONFIG, "r", encoding="utf-8") as fh:
        return json.load(fh)
