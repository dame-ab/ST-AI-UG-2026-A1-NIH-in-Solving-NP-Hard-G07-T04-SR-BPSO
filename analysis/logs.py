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
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analysis.machines import MachineMap
from analysis.metrics import jaccard, kuncheva, nogueira
from baselines.lasso import match_index
from common.config import LOG_DIR
from common.data import DATASET_GROUPS

ENET_ROWS = {"elastic_net": ("Elastic Net", "test_acc", "test_bacc"),
             "elastic_net_knn": ("Elastic Net + 3-NN", "test_acc_knn", "test_bacc_knn")}

LASSO_ROWS = {
    "lasso_cv": "Lasso-CV",
    "lasso_cv_knn": "Lasso-CV + 3-NN",
    "lasso_matched": "Lasso-matched",
    "lasso_matched_knn": "Lasso-matched + 3-NN",
}


class LogError(ValueError):
    """A log folder is missing, a log is unreadable or misplaced, or a run exists twice."""


def read_log(path: Path) -> dict:
    """One run log; it must be valid JSON and belong to the dataset and method folder it is in."""
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
        found, _ = (log["dataset"], log["method"]), int(log["run"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise LogError(f"{path}: unreadable log ({exc!r})") from exc
    if found != (path.parent.parent.name, path.parent.name):
        raise LogError(f"{path}: the log says dataset and method are {found}")
    return log


def load_logs(log_dirs=LOG_DIR, only=None, drop=()) -> dict[tuple[str, str], dict[int, dict]]:
    """{(dataset, method): {q: log}} of one log folder or of several folders together.

    Args:
        log_dirs: a folder or a list of folders, each laid out as <dataset>/<method>/run_<q>.json.
        only: function (dataset, method) -> bool that chooses the folders to read.
        drop: fold keys that are not kept (the iteration curves are most of the memory).

    Raises:
        LogError: if a (dataset, method, run) occurs twice, in one folder or in two, or a log is
            unreadable or in the wrong folder.
    """
    out: dict[tuple[str, str], dict[int, dict]] = defaultdict(dict)
    source: dict[tuple, Path] = {}
    for folder in [log_dirs] if isinstance(log_dirs, (str, Path)) else log_dirs:
        if not Path(folder).is_dir():
            raise LogError(f"log folder {folder} does not exist")
        for p in sorted(Path(folder).glob("*/*/run_*.json")):
            if only is not None and not only(p.parent.parent.name, p.parent.name):
                continue
            log = read_log(p)
            key = (log["dataset"], log["method"], int(log["run"]))
            if key in source:
                raise LogError(f"duplicate run {key}: {source[key]} and {p}")
            source[key] = p
            if drop:
                log["folds"] = [{k: v for k, v in f.items() if k not in drop} for f in log["folds"]]
            out[key[:2]][key[2]] = log
    return dict(out)


def logged_datasets(logs) -> list[str]:
    """Datasets that have logs, in the order of the benchmark table."""
    order = {d: i for i, d in enumerate(DATASET_GROUPS["v3"])}
    return sorted({d for d, _ in logs}, key=lambda d: (order.get(d, len(order)), d))


def _fold_mean(log: dict, key: str):
    """Mean of ``key`` over the folds of one run log (NaN if no fold has it)."""
    vals = [f[key] for f in log["folds"] if f.get(key) is not None]
    return float(np.mean(vals)) if vals else np.nan


def _stability(log: dict, key: str = "selected") -> dict:
    """Stability of the subsets selected on the outer folds of one run (``analysis.metrics``).

    Kuncheva is reported only when every fold selected the same number of genes; Nogueira's
    estimator (equal to mean Kuncheva in that case) and Jaccard are always reported. NaN when the
    log has no gene count (``n_genes``) or a fold lacks its subset.
    """
    nan = {"stab": np.nan, "kun": np.nan, "jac": np.nan}
    D = log.get("n_genes")
    subsets = [f.get(key) for f in log["folds"]]
    if not D or len(subsets) < 2 or any(s is None for s in subsets):
        return nan
    sizes = {len(s) for s in subsets}
    kun = kuncheva(subsets, D) if len(sizes) == 1 and 0 < next(iter(sizes)) < D else np.nan
    return {"stab": nogueira(subsets, D), "kun": kun, "jac": jaccard(subsets)}


def main_machine(logs, dataset: str, machines: MachineMap) -> str | None:
    """The laptop that produced most runs of ``dataset``. Run times are compared only over runs
    from that laptop (results do not depend on the machine; times do)."""
    c = Counter(machines.identify(log) for (d, _), runs in logs.items() if d == dataset for log in runs.values())
    return c.most_common(1)[0][0] if c else None


def machine_note(logs, dataset: str, machines: MachineMap | None = None) -> str | None:
    """One line that says which laptop's times are used and how many runs are left out."""
    machines = machines or MachineMap()
    c = Counter(machines.identify(log) for (d, _), runs in logs.items() if d == dataset for log in runs.values())
    if not c:
        return None
    (main, n), *others = c.most_common()
    left_out = "; ".join(f"{k} of {m}" for m, k in others)
    return f"{dataset}: run times from {main} ({n} runs)" + (f"; times left out: {left_out}" if others else "")


def matched_points(log: dict, ref_log: dict, knn: bool) -> list[dict] | None:
    """Lasso-matched values of every fold: the path point whose size is closest to, and not above,
    the reference panel of the same run and fold. None if the reference lacks a fold."""
    ref_sizes = {fr["fold"]: fr["n_selected"] for fr in ref_log["folds"]}
    if any(fr["fold"] not in ref_sizes for fr in log["folds"]):
        return None
    suffix = "_knn" if knn else ""
    points = []
    for fr in log["folds"]:
        path = fr["path"]
        i = match_index(path["size"], ref_sizes[fr["fold"]])
        points.append({"fold": fr["fold"], "acc": path[f"test_acc{suffix}"][i], "size": path["size"][i],
                       "bacc": path[f"test_bacc{suffix}"][i] if f"test_bacc{suffix}" in path else np.nan})
    return points


def per_run_values(logs, dataset: str, ref: str | None,
                   machines: MachineMap | None = None) -> dict[str, dict[int, dict]]:
    """{row_name: {q: {"acc", "bacc", "size", "fitness", "time", "stab", "kun", "jac", "label",
    "kind"}}} for one dataset. ``stab`` is Nogueira's stability, ``kun`` Kuncheva (equal sizes
    only), ``jac`` Jaccard, all over the outer folds of the run; ``bacc`` is balanced accuracy.
    ``time`` is NaN for runs that were not made on the laptop with most runs of this dataset
    (``analysis.machines``)."""
    rows: dict[str, dict[int, dict]] = {}
    ref_logs = logs.get((dataset, ref), {}) if ref else {}
    machines = machines or MachineMap()
    main = main_machine(logs, dataset, machines)
    tm = lambda log: _fold_mean(log, "time_s") if machines.identify(log) == main else np.nan   # noqa: E731
    for (d, m), runs in logs.items():
        if d != dataset:
            continue
        if m == "elastic_net":                       # own classifier and 3-NN on the same genes
            for name, (label, acc_key, bacc_key) in ENET_ROWS.items():
                rows[name] = {q: {"acc": _fold_mean(log, acc_key), "bacc": _fold_mean(log, bacc_key),
                                  "size": _fold_mean(log, "n_selected"), "fitness": np.nan,
                                  "time": tm(log), "label": label, "kind": "selector",
                                  **_stability(log)} for q, log in runs.items()}
            continue
        if m == "lasso":
            for name, label in LASSO_ROWS.items():
                matched = name.startswith("lasso_matched")
                knn = name.endswith("_knn")
                vals = {}
                for q, log in runs.items():
                    if matched:
                        points = matched_points(log, ref_logs[q], knn) if q in ref_logs else None
                        if points is None:
                            continue
                        acc, bacc, size = (float(np.mean([p[k] for p in points])) for k in ("acc", "bacc", "size"))
                        stab = {"stab": np.nan, "kun": np.nan, "jac": np.nan}   # matched genes are not logged
                    else:
                        acc = _fold_mean(log, "test_acc_knn" if knn else "test_acc")
                        bacc = _fold_mean(log, "test_bacc_knn" if knn else "test_bacc")
                        size = _fold_mean(log, "n_selected")
                        stab = _stability(log)
                    vals[q] = {"acc": acc, "bacc": bacc, "size": size, "fitness": np.nan,
                               "time": tm(log), "label": label, "kind": "selector", **stab}
                if vals:
                    rows[name] = vals
            continue
        rows[m] = {q: {"acc": _fold_mean(log, "test_acc"), "bacc": _fold_mean(log, "test_bacc"),
                       "size": _fold_mean(log, "n_selected"),
                       "fitness": _fold_mean(log, "fitness"), "time": tm(log),
                       "label": log["label"], "kind": log["kind"], **_stability(log)}
                   for q, log in runs.items()}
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
