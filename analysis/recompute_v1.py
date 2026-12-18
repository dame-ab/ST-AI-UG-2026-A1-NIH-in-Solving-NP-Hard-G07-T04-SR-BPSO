"""Add balanced accuracy to campaign v1 logs, in memory only (the JSON files are never changed).

The v1 logs (results/logs/) were written before balanced accuracy was a reported metric, but every
fold stores the genes it selected. Because the outer splits depend only on the run seed q, the
3-NN that produced each logged test accuracy can be rebuilt exactly: same training part, same
genes, same z-scoring. Every rebuilt fold is checked against its logged accuracy, and a mismatch
raises an error, so a recomputed BA is only used when it provably comes from the same predictions.

What can be recovered:
* every metaheuristic: test_bacc (3-NN on the selected genes);
* Lasso-CV: test_bacc_knn only. Lasso's own predictions were not logged, so its own-classifier BA
  and every Lasso-matched value stay NaN for v1.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from analysis.metrics import balanced_accuracy
from common.cv import outer_splits
from common.data import load_dataset
from common.knn import knn_predict


@lru_cache(maxsize=None)
def _dataset(name: str):
    return load_dataset(name)


def add_v1_bacc(logs: dict) -> int:
    """Fill ``n_genes`` and the missing fold-level BA of every log in ``logs`` (in place).

    Returns:
        The number of folds whose BA was recomputed.

    Raises:
        RuntimeError: if a rebuilt 3-NN does not reproduce the logged test accuracy, or the dataset
            file differs from the one the log was produced with.
    """
    n = 0
    for (dataset, method), runs in logs.items():
        ds = _dataset(dataset)
        for q, log in runs.items():
            if log.get("dataset_sha256") and log["dataset_sha256"] != ds.sha256:
                raise RuntimeError(f"{dataset}: local file differs from the one used for the logs")
            log.setdefault("n_genes", ds.N)
            cfg = log["config"]
            folds = outer_splits(ds.y, q, cfg["cv"]["K_out_max"])
            k = cfg["fitness"]["knn_k"]
            acc_key, bacc_key = ("test_acc_knn", "test_bacc_knn") if method == "lasso" else ("test_acc", "test_bacc")
            for fr in log["folds"]:
                if bacc_key in fr or fr.get("selected") is None:
                    continue
                tr, te = folds[fr["fold"] - 1]
                idx = np.asarray(fr["selected"], dtype=int)
                if idx.size:
                    pred = knn_predict(ds.X[tr][:, idx], ds.y[tr], ds.X[te][:, idx], ds.C, k)
                else:
                    pred = np.full(len(te), np.bincount(ds.y[tr], minlength=ds.C).argmax())
                acc = float(np.mean(pred == ds.y[te]))
                if not np.isclose(acc, fr[acc_key]):
                    raise RuntimeError(f"{dataset}/{method} run {q} fold {fr['fold']}: rebuilt accuracy "
                                       f"{acc:.6f} != logged {fr[acc_key]:.6f}")
                fr[bacc_key] = balanced_accuracy(ds.y[te], pred, ds.C)
                n += 1
    return n
