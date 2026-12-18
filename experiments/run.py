"""30-run experiment runner (paper Section 4.1, Table 3).

One task = (dataset, method, run q). Within a task every outer fold f of run q is processed:
the outer and inner splits use seed q, the optimiser uses seed 100 q + f. Each task writes one
JSON log, results/logs/<dataset>/<method>/run_<q>.json; existing logs are skipped, so an
interrupted campaign resumes where it stopped. Runs are spread over processes, each pinned to
one BLAS thread, so wall-clock times are comparable across methods.

Examples
    python -m experiments.run --methods lasso random_search --datasets colon --runs 1-30 --jobs 8
    python -m experiments.run --methods all --datasets all --runs 1-30
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # must happen before NumPy is imported (inherited by workers)

import argparse
import json
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from common.config import LOG_DIR, ROOT, load_config
from common.cv import inner_splits, optimizer_seed, outer_splits
from common.data import DATASETS, load_dataset
from common.fitness import WrapperFitness
from analysis.metrics import balanced_accuracy
from common.knn import knn_predict
from experiments.methods import METHODS, get


@dataclass(frozen=True)
class FoldContext:
    """What a metaheuristic may see: the outer-training part only (never D_te)."""
    X_tr: np.ndarray
    y_tr: np.ndarray
    n_classes: int
    q: int
    f: int
    seed: int


@lru_cache(maxsize=None)
def _dataset(name: str):
    """Load a dataset once per worker process and reuse it for every task of that worker."""
    return load_dataset(name)


def _round(seq, nd=6):
    """Round a curve to ``nd`` decimals to keep the JSON logs small."""
    return [round(float(v), nd) for v in seq]


def _git_commit() -> str | None:
    """Current commit hash, logged for reproducibility; None outside a git checkout."""
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def _environment() -> dict:
    """Software and hardware details stored in every run log."""
    import scipy
    import sklearn
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "blas_threads": os.environ.get("OMP_NUM_THREADS"),
        "git_commit": _git_commit(),
    }


def run_fold(method_name: str, ds, tr, te, q: int, f: int, cfg: dict) -> dict:
    """Run one method on outer fold ``f`` of run ``q`` and return its fold record.

    Selectors (Lasso) receive the raw fold data. Metaheuristics receive the shared wrapper
    fitness and a context with the outer-training part only; their mask is then scored once on
    the outer test fold with 3-NN. For metaheuristics ``time_s`` covers the search only, not
    the final test; for selectors it covers the whole selector call.
    """
    method = get(method_name)
    fn = method.resolve()
    X_tr, y_tr, X_te, y_te = ds.X[tr], ds.y[tr], ds.X[te], ds.y[te]
    inner = inner_splits(y_tr, q, cfg["cv"]["K_in_max"])
    seed = optimizer_seed(q, f)
    rec = {"fold": f, "seed": seed, "n_train": int(len(tr)), "n_test": int(len(te)),
           "K_in": len(inner)}

    if method.kind == "selector":
        t0 = time.perf_counter()
        out = fn(X_tr, y_tr, X_te, y_te, inner, ds.C, seed, cfg)
        rec["time_s"] = time.perf_counter() - t0
        rec.update(out)
        return rec

    fcfg = {**cfg["fitness"], **method.fitness}           # per-method overrides (e.g. alpha = 1)
    fit = WrapperFitness(X_tr, y_tr, inner, ds.C, alpha=fcfg["alpha"], k=fcfg["knn_k"],
                         balanced=fcfg.get("balanced_error", False))
    ctx = FoldContext(X_tr=X_tr, y_tr=y_tr, n_classes=ds.C, q=q, f=f, seed=seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    res = fn(fit, ctx, rng, cfg, **method.kwargs)
    rec["time_s"] = time.perf_counter() - t0

    idx = np.flatnonzero(res.mask)
    if idx.size:
        pred = knn_predict(X_tr[:, idx], y_tr, X_te[:, idx], ds.C, cfg["fitness"]["knn_k"])
    else:  # only reachable by penalty-only baselines; predict the training majority
        pred = np.full(len(y_te), np.bincount(y_tr, minlength=ds.C).argmax())
    rec.update({
        "test_acc": float(np.mean(pred == y_te)),
        "test_bacc": balanced_accuracy(y_te, pred, ds.C),
        "y_test": y_te.tolist(),
        "y_pred": pred.tolist(),
        "n_selected": int(idx.size),
        "selected": idx.tolist(),
        "fitness": float(res.fitness),
        "inner_cv_error": float(res.error),
        "n_evals": int(res.n_evals),
        "curve": _round(res.curve),
        "size_curve": [int(v) for v in res.size_curve],
        "mean_size_curve": _round(res.mean_size_curve, 3),
        "extra": res.extra,
    })
    return rec


def run_task(dataset: str, method_name: str, q: int, cfg: dict, out_path: str) -> str:
    """Run every outer fold of run ``q``, write the JSON log atomically and return a summary line."""
    ds = _dataset(dataset)
    folds = outer_splits(ds.y, q, cfg["cv"]["K_out_max"])
    records = [run_fold(method_name, ds, tr, te, q, f, cfg) for f, (tr, te) in enumerate(folds, start=1)]

    def mean(key):
        vals = [r[key] for r in records if key in r]
        return float(np.mean(vals)) if vals else None

    log = {
        "dataset": dataset,
        "dataset_sha256": ds.sha256,
        "method": method_name,
        "label": get(method_name).label,
        "kind": get(method_name).kind,
        "kwargs": get(method_name).kwargs,
        "run": q,
        "n_genes": ds.N,
        "K_out": len(folds),
        "summary": {k: mean(k) for k in ("test_acc", "test_bacc", "test_acc_knn", "test_bacc_knn",
                                         "n_selected", "fitness", "time_s")},
        "folds": records,
        "config": cfg,
        "environment": _environment(),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(log, separators=(",", ":")), encoding="utf-8")
    tmp.replace(out)
    return f"{dataset:12s} {method_name:16s} run {q:2d}  acc={log['summary']['test_acc']:.4f}  " \
           f"|s|={log['summary']['n_selected']:.1f}  t={log['summary']['time_s']:.1f}s"


# Scheduling order of the methods (cheap and essential first); see the comment in main().
PRIORITY = ["srbpso", "random_search", "f500_bpso", "lasso",
            "srbpso_V1", "srbpso_V2", "srbpso_V3", "srbpso_V4", "srbpso_V5", "srbpso_V6",
            "srbpso_H1", "srbpso_H2", "mrmr", "sahu2026", "elastic_net", "bgwo", "bpso",
            "bpso_unrepaired"]


def log_path(dataset: str, method: str, q: int, log_dir: Path = LOG_DIR) -> Path:
    """Path of the log of one task: ``<log_dir>/<dataset>/<method>/run_<q>.json``."""
    return Path(log_dir) / dataset / method / f"run_{q:02d}.json"


def _parse_runs(spec: str) -> list[int]:
    """Parse a run list such as ``"1-30"`` or ``"1,2,5-7"`` into run numbers."""
    runs: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            runs.extend(range(int(a), int(b) + 1))
        else:
            runs.append(int(part))
    return runs


def main(argv=None) -> int:
    """Command-line entry point; returns 1 if any task failed, else 0."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["all"], help="method names or 'all' / 'main' / 'ablation'")
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--runs", default="1-30", help="e.g. 1-30 or 1,2,5")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--config", default=None)
    ap.add_argument("--log-dir", default=None,
                    help="default: results/<log_subdir of the config> (logs_v2 for the v2 config)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.log_dir is None:
        args.log_dir = str(LOG_DIR.parent / cfg.get("log_subdir", "logs"))
    if args.methods in (["all"], ["main"], ["ablation"]):
        sel = args.methods[0]
        methods = [m for m, spec in METHODS.items() if sel == "all" or spec.group == sel]
    else:
        methods = [get(m).name for m in args.methods]
    datasets = list(DATASETS) if args.datasets == ["all"] else args.datasets
    runs = _parse_runs(args.runs)

    for d in datasets:      # download / validate once in the parent, not in every worker
        load_dataset(d)

    tasks = []
    for d in datasets:
        for m in methods:
            for q in runs:
                p = log_path(d, m, q, Path(args.log_dir))
                if p.exists() and not args.overwrite:
                    continue
                tasks.append((d, m, q, cfg, str(p)))
    # Essentials first on every dataset, slowest baselines last, so a campaign stopped early
    # still has complete method x dataset blocks. Order does not affect any result (fixed seeds).
    prio = {m: i for i, m in enumerate(PRIORITY)}
    tasks.sort(key=lambda t: (prio.get(t[1], len(PRIORITY)), datasets.index(t[0]), t[2]))
    print(f"{len(tasks)} task(s) to run on {args.jobs} worker(s)", flush=True)
    if not tasks:
        return 0

    failures = 0
    if args.jobs == 1:
        for t in tasks:
            print(run_task(*t), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futs = {pool.submit(run_task, *t): t for t in tasks}
            for fut in as_completed(futs):
                try:
                    print(fut.result(), flush=True)
                except Exception as exc:  # keep the campaign going; report at the end
                    failures += 1
                    d, m, q = futs[fut][:3]
                    print(f"FAILED {d} {m} run {q}: {exc!r}", file=sys.stderr, flush=True)
    if failures:
        print(f"{failures} task(s) failed", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
