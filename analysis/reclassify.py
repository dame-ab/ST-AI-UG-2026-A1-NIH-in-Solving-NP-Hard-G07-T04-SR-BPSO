"""Score every logged panel with other classifiers, without a new search (PREREGISTRATION_v3.md, 9, 3a).

For each logged fold the outer split is rebuilt from the run number, the selected genes are z-scored on
the outer-training part, the classifier is trained there and tested once on the outer test fold:

    svm_linear   SVC(kernel="linear", C=1)
    rf           RandomForestClassifier(n_estimators=500, random_state=100 q + f)
    knn3         the 3-NN of the campaign (check only)

Before any score is computed, the 3-NN is rebuilt and must reproduce the logged result of every fold;
otherwise the run is refused. One difference is accepted and counted (``distance_ties``): a test sample
whose third and fourth neighbour are equally far. Selectors scored their genes in rank order, the log holds
them sorted, and the order decides how rounding breaks such a tie. An empty panel predicts the training majority, as in the runner.

One JSON file per run goes to <out-dir>/<dataset>/<method>/run_<q>.json, so an interrupted call resumes;
reclassified.csv collects one line per fold and classifier. The logs are never changed. The Lasso panel is
the Lasso-CV panel; Lasso-matched panels are not logged.

    python -m analysis.reclassify --log-dir results/logs_v3 results/logs_v2 --classifiers svm_linear rf \\
        --out-dir results/reclassified_v3 --jobs 4
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # must happen before NumPy is imported (inherited by workers)

import argparse
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from analysis.campaign import CURVES, CampaignError, check_provenance, log_problems
from analysis.logs import LogError, load_logs
from analysis.metrics import balanced_accuracy
from analysis.output import OutputError, safe_out_dir
from analysis.stats import CONFIRMATORY_RUNS, write_csv
from common.cv import optimizer_seed, outer_splits
from common.data import load_dataset
from common.knn import knn_predict, zscore_stats
from common.pool import run_all

CLASSIFIERS = ("knn3", "svm_linear", "rf")
KNN_TOLERANCE = 1e-12
TIE_TOLERANCE = 1e-10


class ReclassifyError(ValueError):
    """A log does not match its data, or stored scores do not match their log."""


def panel_digest(log: dict) -> str:
    """Fingerprint of the gene panels of a run, to tie stored scores to the log they come from."""
    panels = [[f["fold"], sorted(f["selected"])] for f in sorted(log["folds"], key=lambda f: f["fold"])]
    return hashlib.sha256(json.dumps(panels).encode()).hexdigest()


def classify(name: str, A: np.ndarray, y_tr: np.ndarray, B: np.ndarray, seed: int) -> np.ndarray:
    """Predictions of the SVM or the random forest on z-scored panels."""
    model = SVC(kernel="linear", C=1) if name == "svm_linear" else \
        RandomForestClassifier(n_estimators=500, random_state=seed)
    return model.fit(A, y_tr).predict(B)


def differs_only_at_ties(A: np.ndarray, B: np.ndarray, pred, logged, k: int) -> bool:
    """True if every sample of ``B`` with another logged prediction has its k-th and (k+1)-th nearest
    row of ``A`` at the same distance (up to rounding), so that the vote depends on the gene order."""
    changed = np.flatnonzero(np.asarray(pred) != np.asarray(logged))
    if changed.size and A.shape[0] <= k:
        return False
    for i in changed:
        d = np.sort(((B[i] - A) ** 2).sum(axis=1))
        if abs(d[k] - d[k - 1]) > TIE_TOLERANCE * max(d[k], 1.0):
            return False
    return True


def reclassify_run(log: dict, ds, classifiers) -> dict:
    """Scores of all panels of one run log.

    Raises:
        ReclassifyError: if the log is damaged, was made with another data file, or its 3-NN balanced
            accuracy cannot be reproduced.
    """
    where = f"{log['dataset']}/{log['method']} run {log['run']}"
    problems = log_problems(log)
    if problems:
        raise ReclassifyError(f"{where}: {problems[0]}")
    if log["dataset_sha256"] != ds.sha256:
        raise ReclassifyError(f"{where}: the data file differs from the one used for the log")
    q, k = int(log["run"]), log["config"]["fitness"]["knn_k"]
    splits = outer_splits(ds.y, q, log["config"]["cv"]["K_out_max"])
    folds = []
    for fr in sorted(log["folds"], key=lambda f: f["fold"]):
        tr, te = splits[fr["fold"] - 1]
        y_tr, y_te, idx = ds.y[tr], ds.y[te], np.asarray(fr["selected"], dtype=int)
        X_tr, X_te = ds.X[tr][:, idx], ds.X[te][:, idx]
        majority = np.full(len(te), np.bincount(y_tr, minlength=ds.C).argmax())
        knn = knn_predict(X_tr, y_tr, X_te, ds.C, k) if idx.size else majority
        mu, sd = zscore_stats(X_tr)
        A, B, seed = (X_tr - mu) / sd, (X_te - mu) / sd, optimizer_seed(q, fr["fold"])
        has_knn = "test_bacc_knn" in fr                    # Lasso and Elastic Net log their own classifier too
        logged = fr["test_bacc_knn" if has_knn else "test_bacc"]
        y_logged = fr.get("y_pred_knn" if has_knn else "y_pred")
        ties = 0 if y_logged is None else int(np.sum(knn != np.asarray(y_logged)))
        if (ties or abs(balanced_accuracy(y_te, knn) - logged) > KNN_TOLERANCE) and not (
                ties and differs_only_at_ties(A, B, knn, y_logged, k)):
            raise ReclassifyError(f"{where} fold {fr['fold']}: the 3-NN gives {balanced_accuracy(y_te, knn):.6f}, "
                                  f"the log says {logged:.6f}")
        pred = {c: knn if c == "knn3" else classify(c, A, y_tr, B, seed) if idx.size else majority
                for c in classifiers}
        folds.append({"fold": fr["fold"], "n_selected": int(idx.size), "distance_ties": ties,
                      "y_test": y_te.tolist(),
                      "y_pred": {c: p.tolist() for c, p in pred.items()},
                      "bacc": {c: balanced_accuracy(y_te, p) for c, p in pred.items()}})
    return {"dataset": log["dataset"], "method": log["method"], "run": q, "dataset_sha256": ds.sha256,
            "panels": panel_digest(log), "sklearn": sklearn.__version__, "folds": folds}


@lru_cache(maxsize=1)
def _dataset(name: str):
    """The dataset of the current task; tasks are sorted by dataset, so one is enough."""
    return load_dataset(name)


def _score_path(out: Path, dataset: str, method: str, q: int) -> Path:
    return out / dataset / method / f"run_{q:02d}.json"


def _read_scores(path: Path) -> dict | None:
    """Stored scores of one run; None if the file does not exist."""
    if not path.exists():
        return None
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
        if any(abs(balanced_accuracy(f["y_test"], p) - f["bacc"][c]) > KNN_TOLERANCE
               for f in rec["folds"] for c, p in f["y_pred"].items()):
            raise ReclassifyError(f"{path}: a score does not match its predictions")
        return rec if rec["panels"] else None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ReclassifyError(f"{path}: unreadable scores ({exc!r}); delete the file and run again") from exc


def _run_task(log: dict, classifiers, path: Path) -> str:
    """Score one run and store it, together with scores that the file already holds."""
    new, old = reclassify_run(log, _dataset(log["dataset"]), classifiers), _read_scores(path)
    if old:
        for f, g in zip(new["folds"], old["folds"]):
            f["y_pred"], f["bacc"] = {**g["y_pred"], **f["y_pred"]}, {**g["bacc"], **f["bacc"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(new, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)
    return f"{log['dataset']:12s} {log['method']:20s} run {log['run']:2d}"


def _pending(logs: dict, classifiers, out: Path) -> list[tuple]:
    """(log, classifiers still to do, file) of every unfinished run."""
    tasks = []
    for (d, m), runs in sorted(logs.items()):
        for q, log in sorted(runs.items()):
            path = _score_path(out, d, m, q)
            old = _read_scores(path)
            if old and old["panels"] != panel_digest(log):
                raise ReclassifyError(f"{path}: these scores belong to another panel; delete the file")
            todo = [c for c in classifiers if not old or c not in old["folds"][0]["bacc"]]
            if todo:
                tasks.append((log, todo, path))
    return tasks


def load_reclassified(score_dir: str | Path, logs: dict) -> dict[tuple[str, str, str], dict[int, float]]:
    """{(dataset, method, classifier): {run: BA averaged over the folds}} for the runs in ``logs``.

    Raises:
        ReclassifyError: if stored scores belong to another panel or other folds than the log.
    """
    out: dict[tuple[str, str, str], dict[int, float]] = {}
    for (d, m), runs in logs.items():
        for q, log in runs.items():
            path = _score_path(Path(score_dir), d, m, q)
            rec = _read_scores(path)
            if rec is None:
                continue
            if rec["panels"] != panel_digest(log) or len(rec["folds"]) != len(log["folds"]):
                raise ReclassifyError(f"{path}: these scores belong to another panel than the log")
            for c in rec["folds"][0]["bacc"]:
                out.setdefault((d, m, c), {})[q] = float(np.mean([f["bacc"][c] for f in rec["folds"]]))
    return out


def _csv_rows(out: Path) -> list[dict]:
    """One row per run, fold and classifier of everything stored in ``out``."""
    recs = [_read_scores(p) for p in sorted(out.glob("*/*/run_*.json"))]
    return [{"dataset": r["dataset"], "method": r["method"], "run": r["run"], "fold": f["fold"], "classifier": c,
             "bacc": b, "n_selected": f["n_selected"], "distance_ties": f["distance_ties"]}
            for r in recs for f in r["folds"] for c, b in f["bacc"].items()]


def _execute(tasks: list[tuple], jobs: int) -> int:
    """Run the tasks; returns the number of failures, each of which is printed.

    Every dataset is loaded once in this process first, so that a missing file is downloaded once and not
    by every worker.
    """
    broken = set()
    for d in dict.fromkeys(t[0]["dataset"] for t in tasks):
        try:
            load_dataset(d)
        except Exception as exc:  # the other datasets can still be scored
            broken.add(d)
            print(f"FAILED dataset {d}: {exc!r}", file=sys.stderr)
    ready = [t for t in tasks if t[0]["dataset"] not in broken]
    result = run_all(_run_task, ready, jobs, lambda t: f"{t[0]['dataset']}/{t[0]['method']} run {t[0]['run']}")
    return len(result.failures) + len(tasks) - len(ready)


def main(argv=None) -> int:
    """Command-line entry point; 0 if every panel was scored, 1 if some failed, 2 if the call is refused."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log-dir", nargs="+", required=True, help="one or more log folders, read together")
    ap.add_argument("--out-dir", required=True, help="new folder for the scores (never a frozen one)")
    ap.add_argument("--classifiers", nargs="+", choices=CLASSIFIERS, required=True)
    ap.add_argument("--datasets", nargs="+", default=None, help="default: every logged dataset")
    ap.add_argument("--methods", nargs="+", default=None, help="default: every logged method")
    ap.add_argument("--jobs", type=int, default=1)
    args = ap.parse_args(argv)
    try:
        out = safe_out_dir(args.out_dir, args.log_dir)
        logs = {(d, m): {q: log for q, log in runs.items() if q in CONFIRMATORY_RUNS}
                for (d, m), runs in load_logs(args.log_dir, only=lambda d, m: (
                    (not args.datasets or d in args.datasets) and (not args.methods or m in args.methods)),
                    drop=CURVES).items()}
        print("logs merged from:", *check_provenance(logs), sep="\n  ", file=sys.stderr)
        tasks = _pending(logs, args.classifiers, out)
    except (OutputError, LogError, CampaignError, ReclassifyError) as exc:
        print(f"reclassify: nothing done: {exc}", file=sys.stderr)
        return 2
    print(f"{len(tasks)} task(s) on {args.jobs} worker(s)", flush=True)
    failures = _execute(tasks, args.jobs)
    if out.is_dir():
        write_csv(out / "reclassified.csv", _csv_rows(out))
    print(f"{failures} run(s) failed" if failures else f"scores in {out}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
