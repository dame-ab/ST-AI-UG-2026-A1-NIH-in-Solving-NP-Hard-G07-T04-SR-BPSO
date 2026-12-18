"""Offline tests of the Phase 2 baselines on synthetic data: mRMR (MID), mRMR + 3-NN, Elastic Net and
Lasso under the K_max cap, the Sahu et al. (2026) mRMR-BLO re-implementation, and unrepaired BPSO
(alpha = 1). Every baseline also gets the outer-fold leakage check of revision R6.
Run:  python -m tests.test_baselines_v2"""
from __future__ import annotations

import copy
import math

import numpy as np

from baselines.lasso import capped_index
from baselines.mrmr import _mi_from_joint, _onehot, mrmr_mid
from common.config import load_config
from common.cv import outer_splits
from common.optim import budget
from experiments.run import run_fold
from tests.test_v2 import _DS, _toy


def _cfg():
    cfg = load_config()
    cfg["swarm"]["P"], cfg["swarm"]["T"] = 8, 6
    cfg["srbpso"]["K_max"] = 10
    cfg["lasso"]["n_lambdas"] = 15
    cfg["elastic_net"]["n_lambdas"] = 12
    return cfg


def _both(method, cfg=None):
    """run_fold on clean data and on data whose outer test fold is replaced by noise."""
    cfg = cfg or _cfg()
    X, y = _toy()
    tr, te = outer_splits(y, 1, 5)[0]
    X2 = X.copy()
    X2[te] = np.random.default_rng(99).normal(50.0, 10.0, size=X2[te].shape)
    a = run_fold(method, _DS(X, y, 3), tr, te, 1, 1, copy.deepcopy(cfg))
    b = run_fold(method, _DS(X2, y, 3), tr, te, 1, 1, copy.deepcopy(cfg))
    return a, b, cfg


# ---- shared helpers -----------------------------------------------------------------------------
def test_capped_index_rule():
    assert capped_index([0, 3, 8, 20], [0.5, 0.7, 0.9, 0.95], cap=10) == 2   # best within the cap
    assert capped_index([0, 3, 8, 20], [0.5, 0.9, 0.9, 0.95], cap=10) == 1   # tie -> sparser
    assert capped_index([0, 30, 40], [0.5, 0.9, 0.95], cap=10) == 1          # none fits -> smallest
    assert capped_index([0, 0], [0.5, 0.6], cap=10) == 0


def test_mutual_information_and_mrmr_order():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, (3000, 1))
    H = _onehot(np.hstack([a, a]), 3)
    mi = _mi_from_joint(np.einsum("na,nks->aks", H[:, 0, :], H), 3000)
    p = np.bincount(a[:, 0], minlength=3) / 3000
    assert math.isclose(mi[1], -(p * np.log(p)).sum(), rel_tol=1e-6)          # I(a; a) = H(a)
    X, y = _toy()
    order = mrmr_mid(X, y, 3, 10)
    assert order[0] == 0                                                       # most relevant first
    assert list(mrmr_mid(X, y, 3, 4)) == list(order[:4])                       # prefix property


# ---- selectors ----------------------------------------------------------------------------------
def test_mrmr_baseline_cap_and_leakage():
    a, b, cfg = _both("mrmr")
    assert 1 <= a["n_selected"] <= cfg["srbpso"]["K_max"]
    assert a["selected"] == b["selected"]


def test_elastic_net_cap_and_leakage():
    a, b, cfg = _both("elastic_net")
    assert 1 <= a["n_selected"] <= cfg["srbpso"]["K_max"]
    assert a["selected"] == b["selected"]
    assert 0.0 <= a["test_bacc"] <= 1.0 and 0.0 <= a["test_bacc_knn"] <= 1.0


def test_lasso_capped_rule_and_leakage():
    a, b, cfg = _both("lasso")
    assert a["select"] == "capped_bacc"
    assert 1 <= a["n_selected"] <= cfg["srbpso"]["K_max"]
    assert a["selected"] == b["selected"]


# ---- metaheuristics -----------------------------------------------------------------------------
def test_sahu2026_budget_cap_and_leakage():
    a, b, cfg = _both("sahu2026")
    assert a["n_evals"] <= budget(cfg)
    assert 0 <= a["n_selected"] <= cfg["srbpso"]["K_max"]                      # M = K_max genes searched
    assert len(a["curve"]) == cfg["swarm"]["T"] + 1
    assert all(x >= z for x, z in zip(a["curve"], a["curve"][1:]))
    assert a["selected"] == b["selected"] and a["fitness"] == b["fitness"]
    c, _, _ = _both("sahu2026")
    assert c["selected"] == a["selected"]                                      # reproducible


def test_unrepaired_bpso_uses_alpha_one():
    a, b, _ = _both("bpso_unrepaired")
    assert math.isclose(a["fitness"], a["inner_cv_error"])                     # F = E_CV when alpha = 1
    assert a["selected"] == b["selected"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
