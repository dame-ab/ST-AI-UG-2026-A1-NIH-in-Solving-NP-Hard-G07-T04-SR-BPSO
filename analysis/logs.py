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

from analysis.metrics import jaccard, kuncheva, nogueira
from baselines.lasso import match_index
from common.config import LOG_DIR

ENET_ROWS = {"elastic_net": ("Elastic Net", "test_acc", "test_bacc"),
             "elastic_net_knn": ("Elastic Net + 3-NN", "test_acc_knn", "test_bacc_knn")}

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


def _machine(log: dict) -> tuple:
    e = log.get("environment", {})
    return (e.get("cpu_count"), e.get("platform"))


def _main_machine(logs, dataset: str):
    """The laptop that produced most runs of ``dataset``. Run times are compared only over runs
    from that laptop (results do not depend on the machine; times do)."""
    from collections import Counter
    c = Counter(_machine(log) for (d, _), runs in logs.items() if d == dataset for log in runs.values())
    return c.most_common(1)[0][0] if c else None


def per_run_values(logs, dataset: str, ref: str | None) -> dict[str, dict[int, dict]]:
    """{row_name: {q: {"acc", "bacc", "size", "fitness", "time", "stab", "kun", "jac", "label",
    "kind"}}} for one dataset. ``stab`` is Nogueira's stability, ``kun`` Kuncheva (equal sizes
    only), ``jac`` Jaccard, all over the outer folds of the run; ``bacc`` is balanced accuracy."""
    rows: dict[str, dict[int, dict]] = {}
    ref_logs = logs.get((dataset, ref), {}) if ref else {}
    main = _main_machine(logs, dataset)
    tm = lambda log: _fold_mean(log, "time_s") if _machine(log) == main else np.nan   # noqa: E731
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
                        if q not in ref_logs:
                            continue
                        ref_sizes = {fr["fold"]: fr["n_selected"] for fr in ref_logs[q]["folds"]}
                        if any(fr["fold"] not in ref_sizes for fr in log["folds"]):
                            continue
                        accs, baccs, sizes = [], [], []
                        bkey = "test_bacc_knn" if knn else "test_bacc"
                        for fr in log["folds"]:
                            i = match_index(fr["path"]["size"], ref_sizes[fr["fold"]])
                            accs.append(fr["path"]["test_acc_knn" if knn else "test_acc"][i])
                            baccs.append(fr["path"][bkey][i] if bkey in fr["path"] else np.nan)
                            sizes.append(fr["path"]["size"][i])
                        acc, size = float(np.mean(accs)), float(np.mean(sizes))
                        bacc = float(np.mean(baccs))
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
