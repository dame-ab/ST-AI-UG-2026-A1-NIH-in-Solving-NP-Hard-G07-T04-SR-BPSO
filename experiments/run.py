"""30-run experiment runner (paper Section 4.1, Table 3).

One task = (dataset, method, run q). Within a task every outer fold f of run q is processed:
the outer and inner splits use seed q, the optimiser uses seed 100 q + f. Each task writes one
JSON log, results/logs/<dataset>/<method>/run_<q>.json; existing logs are skipped, so an
interrupted campaign resumes where it stopped. Runs are spread over processes, each pinned to
one BLAS thread, so wall-clock times are comparable across methods.

Examples
    python -m experiments.run --methods lasso random_search --datasets colon --runs 1-30 --jobs 8
    python -m experiments.run --methods all --datasets all --runs 1-30

Campaign v3 (PREREGISTRATION_v3.md): one word selects the methods of a campaign step and sets the
configuration, datasets, runs and log folder; explicit options win. See CAMPAIGN_GROUPS and
``campaign_methods`` in experiments/methods.py.
    python -m experiments.run --methods pilot            # v3-A, v3-B, mRMR; runs 31-35
    python -m experiments.run --methods pilot_v2ref      # v2 reference of the pilot
    python -m experiments.run --methods always --datasets colon      # independent of the pilot
    python -m experiments.run --methods go_a --datasets colon        # or go_b, nogo: the full campaign

Every log records the commit. The groups need a clean commit and the library versions of
requirements.txt. Single methods of campaign v3 need a clean commit too, except for run 99 or with
--allow-dirty. Run 99 is for smoke tests and never goes into results/. If the commit or the source code
changes while the runner works, it finishes the running tasks and stops; the same command continues.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # must happen before NumPy is imported (inherited by workers)

import argparse
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from common.config import LOG_DIR, RESULTS_DIR, ROOT, load_config
from common.cv import (control_subsample, holdout_split, inner_splits, optimizer_seed, outer_splits,
                       repeated_inner_splits)
from common.data import fold_genes, load_dataset, resolve_datasets
from common.fitness import WrapperFitness
from analysis.metrics import balanced_accuracy
from common.knn import knn_predict
from common.pool import run_all
from common.provenance import GitState, git_state, hardware, is_source, library_mismatches
from experiments.methods import CAMPAIGN_GROUPS, METHODS, campaign_methods, config_problem, get, group_key

ENGINE = "srbpso.engine:sr_bpso"
FROZEN_LOG_DIRS = (LOG_DIR, LOG_DIR.parent / "logs_v2")      # campaigns v1 and v2, never written again
SMOKE_RUN = 99                                               # smoke tests and timing, never analysed


@dataclass(frozen=True)
class FoldContext:
    """What a metaheuristic may see: the outer-training part only (never D_te)."""
    X_tr: np.ndarray
    y_tr: np.ndarray
    n_classes: int
    q: int
    f: int
    seed: int
    inner: list | None = None              # inner folds of repeat 1: (train_idx, val_idx) in X_tr
    prior_idx: np.ndarray | None = None    # samples of the prior, hold-out scopes only
    dataset: str | None = None


@lru_cache(maxsize=None)
def _dataset(name: str):
    """Load a dataset once per worker process and reuse it for every task of that worker."""
    return load_dataset(name)


def _round(seq, nd=6):
    """Round a curve to ``nd`` decimals to keep the JSON logs small."""
    return [round(float(v), nd) for v in seq]


def _environment(state: GitState, dirty_allowed: str | None) -> dict:
    """Software and hardware details stored in every run log; collected once, in the parent process.

    ``dirty_allowed`` says why uncommitted code was accepted ("run 99" or "--allow-dirty").
    """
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
        **hardware(),
        "git_commit": state.commit,
        "git_dirty": None if state.dirty is None else bool(state.dirty),
        **({"git_dirty_allowed": dirty_allowed} if dirty_allowed else {}),
    }


def build_wrapper(X_tr, y_tr, n_classes: int, q: int, f: int, cfg: dict,
                  dataset: str | None = None) -> tuple[WrapperFitness, FoldContext]:
    """Search fitness and fold context of a metaheuristic under its effective configuration.

    For the hold-out prior scopes (PREREGISTRATION_v3.md, Section 3) the inner folds are drawn on the
    80% that is left after the hold-out; otherwise on the whole outer-training part.
    """
    seed, cv, sp, fc = optimizer_seed(q, f), cfg["cv"], cfg["srbpso"], cfg["fitness"]
    repeats, scope = cv.get("K_in_repeats", 1), sp.get("prior_scope")
    prior_idx = None
    if scope in ("holdout", "holdout_ctl"):
        if repeats != 1:
            raise ValueError("the hold-out scopes are defined for one inner split only")
        rest, prior_idx = holdout_split(y_tr, seed, sp["prior_holdout_frac"])
        if scope == "holdout_ctl":
            prior_idx = control_subsample(y_tr, rest, prior_idx.size, seed)
        folds = [(rest[a], rest[b]) for a, b in inner_splits(y_tr[rest], q, cv["K_in_max"])]
    else:
        folds = repeated_inner_splits(y_tr, q, f, cv["K_in_max"], repeats)
    inner = folds[: len(folds) // repeats]
    fit = WrapperFitness(X_tr, y_tr, folds, n_classes, alpha=fc["alpha"], k=fc["knn_k"],
                         balanced=fc.get("balanced_error", False), loss=fc.get("loss"),
                         size_norm=fc.get("size_norm", "N"), K_max=sp["K_max"],
                         budget_penalty=fc.get("budget_penalty", 0.0), n_first=len(inner))
    return fit, FoldContext(X_tr=X_tr, y_tr=y_tr, n_classes=n_classes, q=q, f=f, seed=seed, inner=inner,
                            prior_idx=prior_idx, dataset=dataset)


def run_fold(method_name: str, ds, tr, te, q: int, f: int, cfg: dict) -> dict:
    """Run one method on outer fold ``f`` of run ``q`` and return its fold record.

    Selectors (Lasso) receive the raw fold data. Metaheuristics receive the shared wrapper
    fitness and a context with the outer-training part only; their mask is then scored once on
    the outer test fold with 3-NN. For metaheuristics ``time_s`` covers the search only, not
    the final test; for selectors it covers the whole selector call.

    ``cfg`` is the configuration file; the method receives it merged with its own overrides.
    Selectors always get the single inner split of repeat 1.
    """
    method = get(method_name)
    cfg = method.effective_config(cfg)
    fn = method.resolve()
    X_tr, y_tr, X_te, y_te = ds.X[tr], ds.y[tr], ds.X[te], ds.y[te]
    # RNA-seq cohorts only: expression filter fitted on D_tr
    genes = fold_genes(ds, tr) if getattr(ds, "low_expression_filter", False) else None
    if genes is not None:
        X_tr, X_te = X_tr[:, genes], X_te[:, genes]
    inner = inner_splits(y_tr, q, cfg["cv"]["K_in_max"])
    seed = optimizer_seed(q, f)
    rec = {"fold": f, "seed": seed, "n_train": int(len(tr)), "n_test": int(len(te)),
           "K_in": len(inner)}

    if method.kind == "selector":
        t0 = time.perf_counter()
        out = fn(X_tr, y_tr, X_te, y_te, inner, ds.C, seed, cfg)
        rec["time_s"] = time.perf_counter() - t0
        rec.update(out)
        return _restore_gene_indices(rec, genes)

    fit, ctx = build_wrapper(X_tr, y_tr, ds.C, q, f, cfg, getattr(ds, "name", None))
    rec["K_in"] = len(ctx.inner)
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
        "inner_bal_error": float(np.mean(fit.fold_errors(res.mask))),
        "inner_bal_error_folds": "repeat_1" if ctx.prior_idx is None else "holdout_80pct",
    })
    if method.target == ENGINE:
        rec["prior_scope"] = res.extra.get("prior_scope", "outer_train")      # what the engine really used
        if rec["prior_scope"] != cfg["srbpso"].get("prior_scope", "outer_train"):
            raise RuntimeError(f"{method_name}: prior scope {rec['prior_scope']} is not the configured one")
    return _restore_gene_indices(rec, genes)


def _restore_gene_indices(rec: dict, genes: np.ndarray | None) -> dict:
    """Fold record whose gene lists index the whole matrix again instead of the filtered one."""
    if genes is None:
        return rec
    out = {**rec, "n_genes_fold": int(genes.size), "selected": [int(genes[j]) for j in rec["selected"]]}
    if "sub_gbests" in rec.get("extra", {}):
        subs = [[int(genes[j]) for j in panel] for panel in rec["extra"]["sub_gbests"]]
        out["extra"] = {**rec["extra"], "sub_gbests": subs}
    return out


def write_atomic(out: Path, text: str) -> None:
    """Write ``text`` so that ``out`` either does not exist or is complete, even after a crash.

    The text goes to a temporary file of this process, is flushed to the disk and then renamed. On
    Windows the rename fails while a virus scanner holds the file, so it is tried again for a moment.
    """
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.stem}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    for attempt in range(10):
        try:
            os.replace(tmp, out)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(0.2 * (attempt + 1))


def read_finished(path: Path) -> dict | None:
    """The log in ``path``; None if there is none or it is cut off or damaged, so the run must be made."""
    try:
        log = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return log if isinstance(log, dict) and log.get("folds") else None


def run_task(dataset: str, method_name: str, q: int, cfg: dict, out_path: str, environment: dict) -> str:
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
        "group": get(method_name).group,
        "kwargs": get(method_name).kwargs,
        "run": q,
        "n_genes": ds.N,
        "K_out": len(folds),
        "summary": {k: mean(k) for k in ("test_acc", "test_bacc", "test_acc_knn", "test_bacc_knn",
                                         "n_selected", "fitness", "time_s")},
        "folds": records,
        "config": cfg,
        "effective_config": get(method_name).effective_config(cfg),
        "environment": environment,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_atomic(Path(out_path), json.dumps(log, separators=(",", ":")))
    return f"{dataset:12s} {method_name:16s} run {q:2d}  acc={log['summary']['test_acc']:.4f}  " \
           f"|s|={log['summary']['n_selected']:.1f}  t={log['summary']['time_s']:.1f}s"


# Scheduling order of the methods (cheap and essential first); see the comment in main().
PRIORITY = ["srbpso", "random_search", "f500_bpso", "lasso",
            "srbpso_V1", "srbpso_V2", "srbpso_V3", "srbpso_V4", "srbpso_V5", "srbpso_V6",
            "srbpso_H1", "srbpso_H2", "mrmr", "sahu2026", "elastic_net", "bgwo", "bpso",
            "bpso_unrepaired"]
PRIORITY += [m for m in METHODS if m not in PRIORITY]           # new methods in registration order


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


def select_methods(words: list[str], dataset: str, cfg: dict) -> list[str]:
    """Method names for ``--methods`` on one dataset, without duplicates.

    A word is a method name, a registry group (main, ablation, sparsity), a campaign group, or "all",
    which means the 18 methods of campaign v2 and is refused under a v3 configuration. A group may
    contain methods whose module is missing (not in METHODS); the caller must deal with them.
    """
    is_v3 = cfg.get("campaign") == "v3"
    names: list[str] = []
    for word in words:
        if word == "all":
            if is_v3:
                raise SystemExit(f"--methods all is the v2 set; for campaign v3 name one of {sorted(CAMPAIGN_GROUPS)}")
            names += [m for m, spec in METHODS.items() if spec.group != "exp"]
        elif word in ("main", "ablation", "sparsity"):
            names += [m for m, spec in METHODS.items() if spec.group == word]
        elif group_key(word) in CAMPAIGN_GROUPS:
            names += campaign_methods(group_key(word), dataset)
        else:
            names.append(get(word).name)
    if not is_v3:
        new = [m for m in names if m not in METHODS or METHODS[m].group == "exp"]
        if new:
            raise SystemExit(f"{new[0]} belongs to campaign v3; add --config configs/v3.json")
    return list(dict.fromkeys(names))


def _parse_args(argv):
    """Command line with the defaults of the campaign group filled in, and the configuration."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["all"],
                    help="method names, 'all' (v2 set), 'main', 'ablation', or a campaign group: "
                         + ", ".join(CAMPAIGN_GROUPS))
    ap.add_argument("--datasets", nargs="+", default=None, help="names or 'all' (every dataset of the config)")
    ap.add_argument("--runs", default=None, help="e.g. 1-30 or 1,2,5 (default 1-30; pilot 31-35)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--config", default=None)
    ap.add_argument("--log-dir", default=None,
                    help="default: results/<log_subdir of the config> (logs_v2 for the v2 config)")
    ap.add_argument("--overwrite", action="store_true",
                    help="make finished runs again (never those with other settings)")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run single v3 methods with uncommitted code; the analysis refuses such logs")
    ap.add_argument("--skip-unavailable", action="store_true",
                    help="run a campaign group without the methods whose module is missing")
    args = ap.parse_args(argv)
    presets = [CAMPAIGN_GROUPS[group_key(w)] for w in args.methods if group_key(w) in CAMPAIGN_GROUPS]
    if any(p != presets[0] for p in presets):
        ap.error("these campaign groups have different settings; start them one after the other")
    preset = presets[0] if presets else {}
    args.is_group = bool(presets)
    if args.config is None and "config" in preset:
        args.config = str(ROOT / preset["config"])
    cfg = load_config(args.config)
    if args.log_dir is None:
        args.log_dir = str(ROOT / preset["log_dir"] if "log_dir" in preset
                           else LOG_DIR.parent / cfg.get("log_subdir", "logs"))
    args.datasets = args.datasets or preset.get("datasets") or ["all"]
    if args.datasets == ["all"]:
        args.datasets = list(cfg["datasets"])
    args.datasets = resolve_datasets(args.datasets)
    args.runs = _parse_runs(args.runs or preset.get("runs", "1-30"))
    if args.jobs < 1:
        ap.error("--jobs must be at least 1")
    return args, cfg


def _check_folder(log_dir: Path, runs: list[int]) -> None:
    """Refuse the frozen folders, and run 99 anywhere in results/."""
    target = log_dir.resolve()
    if any(target.is_relative_to(p.resolve()) for p in FROZEN_LOG_DIRS):
        raise SystemExit(f"{log_dir} is frozen; choose another folder with --log-dir")
    if SMOKE_RUN in runs and target.is_relative_to(RESULTS_DIR.resolve()):
        raise SystemExit(f"run {SMOKE_RUN} is a smoke test and may not go into {log_dir}; "
                         "give a folder outside results/ with --log-dir")


def _check_code(args, cfg: dict, state: GitState) -> str | None:
    """Refuse code or libraries that cannot be traced; returns why uncommitted code is accepted."""
    libraries = library_mismatches()
    if libraries:
        text = f"other library versions than requirements.txt: {'; '.join(libraries)}"
        if args.is_group:
            raise SystemExit(f"{text}\nInstall them with: python -m pip install -r requirements.txt")
        print(f"WARNING: {text}", file=sys.stderr, flush=True)
    if state.clean:
        return None
    if args.is_group:
        raise SystemExit(f"a campaign group needs committed code, but {state.describe()}")
    if set(args.runs) == {SMOKE_RUN}:
        return f"run {SMOKE_RUN}"
    if args.allow_dirty:
        return "--allow-dirty"
    if cfg.get("campaign") == "v3":
        raise SystemExit(f"campaign v3 needs committed code, but {state.describe()}. "
                         f"Use run {SMOKE_RUN} for a test, or --allow-dirty (the analysis refuses such logs)")
    return None


def _available_methods(args, cfg: dict) -> tuple[dict[str, list[str]], list[str]]:
    """({dataset: methods to run}, methods without a module); the latter are refused by default."""
    plan = {d: select_methods(args.methods, d, cfg) for d in args.datasets}
    missing = list(dict.fromkeys(m for names in plan.values() for m in names if m not in METHODS))
    if missing and not args.skip_unavailable:
        raise SystemExit(f"these methods of the group have no module in baselines/ yet: {', '.join(missing)}\n"
                         "Add --skip-unavailable to run the others now, and run the same command again later.")
    return {d: [m for m in names if m in METHODS] for d, names in plan.items()}, missing


def _stale(log: dict, cfg: dict, is_group: bool) -> str | None:
    """Why an existing log may not be kept as a result of this command, or None."""
    env = log.get("environment", {})
    if is_group and not (env.get("git_commit") and env.get("git_dirty") is False):
        return "it was made with uncommitted or unknown code"
    if "effective_config" not in log and cfg.get("campaign") != "v3":
        return None                                          # v2 log from before this field existed
    return config_problem(log, cfg)


def _plan(args, cfg: dict, methods: dict[str, list[str]], environment: dict) -> list[tuple]:
    """Tasks that still have to run, in scheduling order. Refuses existing logs with other settings."""
    tasks, stale = [], []
    for d, names in methods.items():
        for m in names:
            for q in args.runs:
                path = log_path(d, m, q, Path(args.log_dir))
                log = read_finished(path)
                problem = _stale(log, cfg, args.is_group) if log else None
                if problem:
                    stale.append(f"{path}: {problem}")
                elif log is None or args.overwrite:
                    tasks.append((d, m, q, cfg, str(path), environment))
    if stale:
        raise SystemExit("existing logs do not belong to this command; nothing was run or changed. Move them "
                         f"away first ({len(stale)} file(s)):\n  " + "\n  ".join(stale[:10]))
    # Essentials first on every dataset, slowest baselines last, so a campaign stopped early
    # still has complete method x dataset blocks. Order does not affect any result (fixed seeds).
    prio = {m: i for i, m in enumerate(PRIORITY)}
    order = list(methods)
    return sorted(tasks, key=lambda t: (prio.get(t[1], len(PRIORITY)), order.index(t[0]), t[2]))


def _task_name(task: tuple) -> str:
    return f"{task[0]} {task[1]} run {task[2]}"


def _load_all(tasks: list[tuple]) -> tuple[list[tuple], list[tuple[str, str]]]:
    """Download and check every dataset once in this process; (tasks that can run, failures)."""
    broken = {}
    for d in dict.fromkeys(t[0] for t in tasks):
        try:
            load_dataset(d)
        except Exception as exc:                             # the other datasets can still run
            broken[d] = repr(exc)
            print(f"FAILED dataset {d}: {exc!r}", file=sys.stderr, flush=True)
    return [t for t in tasks if t[0] not in broken], [(_task_name(t), broken[t[0]]) for t in tasks if t[0] in broken]


def _code_changed(start: GitState) -> str | None:
    """Asked before every task: has the code changed since the start?"""
    now = git_state()
    if now.commit != start.commit:
        return f"HEAD moved from {start.commit} to {now.commit}"
    changed = [p for p in now.dirty or () if is_source(p)]
    if start.clean and changed:
        return f"source files changed: {', '.join(changed[:5])}"
    return None


def main(argv=None) -> int:
    """Command-line entry point; 0 if everything ran, 1 if a task failed or was not started."""
    args, cfg = _parse_args(argv)
    methods, missing = _available_methods(args, cfg)
    _check_folder(Path(args.log_dir), args.runs)
    state = git_state()
    tasks = _plan(args, cfg, methods, _environment(state, _check_code(args, cfg, state)))
    print(f"{len(tasks)} task(s) to run on {args.jobs} worker(s)", flush=True)
    tasks, failures = _load_all(tasks)
    result = run_all(run_task, tasks, args.jobs, _task_name, lambda: _code_changed(state))
    failures += result.failures

    if result.stopped:
        print(f"STOPPED: {result.stopped}. {result.not_started} task(s) not started. "
              "Run the same command again to continue with the present code.", file=sys.stderr)
    if missing:
        print(f"NOT RUN, module missing: {', '.join(missing)}", file=sys.stderr)
    if failures:
        print(f"{len(failures)} task(s) failed; run the same command again to repeat them:", file=sys.stderr)
        for name, reason in failures:
            print(f"  {name}: {reason}", file=sys.stderr)
    return 1 if failures or result.stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
