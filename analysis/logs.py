"""Read the per-run JSON logs and turn them into paired per-run values.

Every reported number is a per-run value: the mean over the K_out outer folds of run q. That gives
30 paired values per (method, dataset), paired by q because all methods share the same splits.

The Lasso log is expanded into four rows:
    lasso_cv           Lasso-CV genes, Lasso's own classifier
    lasso_cv_knn       Lasso-CV genes, 3-NN classifier
    lasso_matched      lambda matched to the reference method's subset size, Lasso's classifier
    lasso_matched_knn  the same matched genes, 3-NN classifier
The matched rows need the reference method's (usually SR-BPSO's) per-fold subset sizes.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from baselines.lasso import match_index
from common.config import LOG_DIR

LASSO_ROWS = {
    "lasso_cv": "Lasso-CV",
    "lasso_cv_knn": "Lasso-CV + 3-NN",
    "lasso_matched": "Lasso-matched",
    "lasso_matched_knn": "Lasso-matched + 3-NN",
}


def load_logs(log_dir: Path = LOG_DIR) -> dict[tuple[str, str], dict[int, dict]]:
    """{(dataset, method): {q: log}}"""
    out: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    for p in sorted(Path(log_dir).glob("*/*/run_*.json")):
        log = json.loads(p.read_text(encoding="utf-8"))
        out[(log["dataset"], log["method"])][int(log["run"])] = log
    return dict(out)


def _fold_mean(log: dict, key: str):
    """Mean of ``key`` over the folds of one run log (NaN if no fold has it)."""
    vals = [f[key] for f in log["folds"] if f.get(key) is not None]
    return float(np.mean(vals)) if vals else np.nan


def per_run_values(logs, dataset: str, ref: str | None) -> dict[str, dict[int, dict]]:
    """{row_name: {q: {"acc", "size", "fitness", "time", "label", "kind"}}} for one dataset."""
    rows: dict[str, dict[int, dict]] = {}
    ref_logs = logs.get((dataset, ref), {}) if ref else {}
    for (d, m), runs in logs.items():
        if d != dataset:
            continue
        if m == "lasso":
            for name, label in LASSO_ROWS.items():
                matched = name.startswith("lasso_matched")
                knn = name.endswith("_knn")
                vals = {}
                for q, log in runs.items():
                    if matched:
                        if q not in ref_logs:
                            continue
                        ref_sizes = {fr["fold"]: fr["n_selected"] for fr in ref_logs[q]["folds"]}
                        if any(fr["fold"] not in ref_sizes for fr in log["folds"]):
                            continue
                        accs, sizes = [], []
                        for fr in log["folds"]:
                            i = match_index(fr["path"]["size"], ref_sizes[fr["fold"]])
                            accs.append(fr["path"]["test_acc_knn" if knn else "test_acc"][i])
                            sizes.append(fr["path"]["size"][i])
                        acc, size = float(np.mean(accs)), float(np.mean(sizes))
                    else:
                        acc = _fold_mean(log, "test_acc_knn" if knn else "test_acc")
                        size = _fold_mean(log, "n_selected")
                    vals[q] = {"acc": acc, "size": size, "fitness": np.nan,
                               "time": _fold_mean(log, "time_s"), "label": label, "kind": "selector"}
                if vals:
                    rows[name] = vals
            continue
        rows[m] = {q: {"acc": _fold_mean(log, "test_acc"), "size": _fold_mean(log, "n_selected"),
                       "fitness": _fold_mean(log, "fitness"), "time": _fold_mean(log, "time_s"),
                       "label": log["label"], "kind": log["kind"]} for q, log in runs.items()}
    return rows


def mean_curves(logs, dataset: str, method: str, key: str = "curve") -> np.ndarray | None:
    """(runs x (T+1)) array: per run, the fold-mean of a per-iteration curve."""
    runs = logs.get((dataset, method))
    if not runs:
        return None
    mats = []
    for q in sorted(runs):
        curves = [f[key] for f in runs[q]["folds"] if f.get(key)]
        if curves:
            L = min(len(c) for c in curves)
            mats.append(np.mean([c[:L] for c in curves], axis=0))
    if not mats:
        return None
    L = min(len(m) for m in mats)
    return np.array([m[:L] for m in mats])
