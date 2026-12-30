"""Tests of the MASA-PSO port (PREREGISTRATION_v3.md, Section 10, [C23]) on synthetic data.

Run:  python -m tests.test_v3_masa_pso

RELEASED holds results of the released classes themselves. They were made once with a script that is not
in this repository: it checked the SHA-256 of PSO.py (commit 8403ffab), cut the definitions Particle,
Swarm, unbalanceAcc, fast_cal and Div_Nbr (and z_score of utils.py) out of the files, ran them on
``synthetic(...)`` after ``np.random.seed(seed)`` with the loop of the released main block, and stored what
is below. numpy's argsort was made stable for it, because the default order of ties depends on the
processor; with the default sort on both sides the results were identical as well.
"""
from __future__ import annotations

import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import baselines.masa_pso as masa
import tools.make_mic_ranks as ranks
from common.config import DATA_DIR, ROOT, load_config
from common.cv import outer_splits
from common.data import dataset_path, load_dataset
from experiments.methods import METHODS
from experiments.run import FoldContext, run_fold

NO_LIMITS = {**masa.SETTINGS, "K_max": None, "max_evals": None}
RUN = 99
# (data seed, samples, genes, classes, iterations, seed of the search) -> output of the released classes
RELEASED = {
    (21, 32, 90, 2, 60, 5): {
        "panel": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27,
                  28, 29, 30, 31, 32, 33, 34, 37, 40, 41, 42, 43, 45, 46, 47, 48, 49, 50, 51, 52, 53, 56, 57, 58, 59,
                  60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 71],
        "fitness": 0.8501765145637604, "n_evals": 6255, "lengths": [15, 29, 44, 72, 58],
        "n_opposite": 56, "n_forward": 20, "next_random": 0.4182833232368677},
    (22, 36, 200, 3, 50, 6): {
        "panel": [0, 1, 2, 3, 4, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 31, 33, 35, 36, 37,
                  38, 39, 41, 42, 45, 47, 48, 49, 50, 52, 57, 58, 60, 61, 64, 66, 67, 69, 72, 73, 74, 76, 77, 78, 79],
        "fitness": 0.8334011848843882, "n_evals": 5473, "lengths": [2, 8, 4, 5, 7],
        "n_opposite": 35, "n_forward": 17, "next_random": 0.9759900577976586},
}


def synthetic(seed, n, N, C):
    """Scaled training data (float32, one gene after the other in memory, as in the released script)."""
    r = np.random.RandomState(seed)
    y = r.permutation(np.arange(n) % C)
    X = r.normal(size=(n, N))
    X[:, :N // 5] += 0.8 * y[:, None] * r.choice([-1, 1], N // 5)
    return masa.scale_training(X).T[np.arange(N)].T, y


class _DS:
    """Minimal dataset object for run_fold and for the ranking tool."""

    def __init__(self, sizes=(16, 16, 16), N=700, seed=0, rnaseq=False):
        r = np.random.default_rng(seed)
        self.y = np.repeat(np.arange(len(sizes)), sizes)
        self.X = r.normal(size=(self.y.size, N)) + 0.7 * self.y[:, None] * (np.arange(N) < N // 10)
        if rnaseq:
            self.X[:, ::7] = 0.0
        self.C, self.N, self.name, self.sha256 = len(sizes), N, "toy", "none"
        self.low_expression_filter = rnaseq


class _FakeMINE:
    """Stand-in for minepy: the squared correlation, rounded so that ties occur."""

    def compute_score(self, x, y):
        sd = np.std(x) * np.std(y)
        self.value = 0.0 if sd == 0 else round(float(np.mean((x - np.mean(x)) * (y - np.mean(y))) / sd) ** 2, 2)

    def mic(self):
        return self.value


class _Ranked:
    """Context manager: a ranking file for ``ds`` in a temporary folder that the method reads."""

    def __init__(self, ds):
        self.ds, self.tmp = ds, tempfile.TemporaryDirectory()

    def __enter__(self):
        self.dir = Path(self.tmp.name)
        with mock.patch.object(ranks, "_dataset", lambda name: self.ds), \
                mock.patch.object(ranks, "_minepy", lambda: _FakeMINE):
            self.path, _ = ranks.make("toy", RUN, self.dir)
        self.patch = mock.patch.object(masa, "RANK_DIR", self.dir)
        self.patch.start()
        return self

    def __exit__(self, *exc):
        self.patch.stop()
        self.tmp.cleanup()


def _cfg(**settings):
    """v3 configuration; ``settings`` override those of the method for a short test."""
    return load_config(ROOT / "configs" / "v3.json"), mock.patch.dict(masa.SETTINGS, settings)


def _fold(ds, f=1, X_te=None, **settings):
    tr, te = outer_splits(ds.y, RUN)[f - 1]
    if X_te is not None:
        ds.X[te] = X_te
    cfg, patch = _cfg(**settings)
    with patch:
        return run_fold("masa_pso", ds, tr, te, RUN, f, cfg)


def _watched(calls):
    """Patch both scoring functions so that every scored panel is appended to ``calls``."""
    patches = []
    for name in ("leave_one_out", "on_training_samples"):
        original = getattr(masa.Objective, name)

        def scored(self, panel, *args, _original=original, _name=name, **kwargs):
            out = _original(self, panel, *args, **kwargs)
            calls.append((_name, int(panel.sum()), out))
            return out
        patches.append(mock.patch.object(masa.Objective, name, scored))
    return patches


def _watched_search(X, y, C, seed, st):
    calls = []
    patches = _watched(calls)
    with patches[0], patches[1]:
        result = masa.search(X, y, C, np.random.default_rng(seed), st)
    return result, calls


def _refused(call, *words):
    try:
        call()
    except masa.RankingError as exc:
        assert all(w in str(exc) for w in words), exc
        return
    raise AssertionError("the ranking was accepted")


# ---- equivalence with the released code ---------------------------------------------------------
def test_same_panel_and_fitness_as_the_released_classes():
    assert RELEASED
    for (data_seed, n, N, C, max_iter, seed), want in RELEASED.items():
        X, y = synthetic(data_seed, n, N, C)
        rng = np.random.RandomState(seed)
        result = masa.search(X, y, C, rng, {**NO_LIMITS, "max_iter": max_iter})
        swarm = result.swarm
        assert np.flatnonzero(swarm.best_on).tolist() == want["panel"]
        # identical on the machine that made the reference; other BLAS kernels differ by about 5e-10
        assert abs(swarm.best.fitness - want["fitness"]) < 1e-8
        assert swarm.objective.n_evals == want["n_evals"] and swarm.lengths == want["lengths"]
        # the same amount of random numbers was used, so the two searches did not part anywhere
        assert rng.random_sample() == want["next_random"]
        assert want["n_opposite"] > 0 and want["n_forward"] > 0        # the case reaches both elite steps


# ---- objective ----------------------------------------------------------------------------------
def test_leave_one_out_score_against_a_plain_loop():
    X, y = synthetic(3, 30, 40, 3)
    X[7] = X[2]                                       # equal distances: the smaller sample index wins
    X[9] = X[2]
    y = y.copy()
    y[[2, 7, 9]] = [0, 1, 1]
    obj = masa.Objective(X, y, 3, NO_LIMITS)
    panel = np.arange(40) < 12
    recalls = np.zeros(3)
    for i in range(30):
        d = [np.float32(np.abs(X[i, panel].astype(float) - X[j, panel]).sum() / 12) if j != i else np.inf
             for j in range(30)]
        recalls[y[i]] += y[d.index(min(d))] == y[i]
    bacc = np.mean(recalls / np.bincount(y))
    score = obj.leave_one_out(panel)
    assert abs(score.bacc - bacc) < 1e-12 and abs(score.fitness - 0.8 * bacc) < 1e-12 and obj.n_evals == 1


def test_distance_score_needs_46_genes_and_is_left_out_at_the_start():
    X, y = synthetic(4, 30, 60, 2)
    obj = masa.Objective(X, y, 2, masa.SETTINGS)
    p45, p46 = np.arange(60) < 45, np.arange(60) < 46
    assert obj.leave_one_out(p45).distance == 0 < obj.leave_one_out(p46).distance <= 0.9
    s = obj.leave_one_out(p46)
    assert abs(s.fitness - (0.8 * s.bacc + 0.2 * s.distance)) < 1e-12
    assert obj.leave_one_out(p46, with_distance=False).distance == 0
    # the elite strategies score the samples the 1-NN was fitted on
    noise = np.random.default_rng(0).permutation(y)
    obj = masa.Objective(X, noise, 2, masa.SETTINGS)
    assert obj.on_training_samples(p45).bacc == 1.0 > obj.leave_one_out(p45).bacc
    _, calls = _watched_search(X, y, 2, 1, {**masa.SETTINGS, "max_evals": 150})
    assert all(out.distance == 0 for _, _, out in calls[:100])


# ---- our two limits -----------------------------------------------------------------------------
def test_never_more_than_3040_evaluations_and_every_score_counts():
    X, y = synthetic(5, 40, 210, 2)
    result, calls = _watched_search(X, y, 2, 1, masa.SETTINGS)
    assert result.swarm.objective.n_evals == len(calls) == 3040
    kinds = [name for name, _, _ in calls]
    assert kinds.count("on_training_samples") > 0 and result.swarm.n_length_changes > 0
    assert len(result.curve) == len(result.size_curve) == len(result.mean_size_curve) < 101
    assert all(b >= a for a, b in zip(result.curve, result.curve[1:]))
    assert result.curve[-1] == max(out.fitness for _, _, out in calls) == result.swarm.best.fitness
    for limit in (101, 200, 777, 1234):               # the limit may fall anywhere in an iteration
        result, calls = _watched_search(X, y, 2, 1, {**masa.SETTINGS, "max_evals": limit})
        assert result.swarm.objective.n_evals == len(calls) == limit


def test_an_empty_panel_counts_as_an_evaluation():
    X, y = synthetic(5, 20, 30, 2)
    obj = masa.Objective(X, y, 2, masa.SETTINGS)
    none = np.zeros(30, dtype=bool)
    assert obj.leave_one_out(none) == obj.on_training_samples(none) == (0.0, 0.0, 0.0) and obj.n_evals == 2


def test_never_more_than_50_genes():
    for seed, N, C in ((1, 210, 2), (2, 600, 4), (3, 60, 2)):
        X, y = synthetic(seed, 32, N, C)
        result, calls = _watched_search(X, y, C, seed, {**masa.SETTINGS, "max_evals": 1500})
        assert max(size for _, size, _ in calls) == 50 or N == 60
        assert max(size for _, size, _ in calls) <= 50
        assert max(result.size_curve) <= 50 and result.swarm.best_on.sum() <= 50
        assert 1 <= result.swarm.scored_on.sum() <= 50
        # the returned panel is the scored one, except for the in-place writes of the released code
        assert np.sum(result.swarm.best_on != result.swarm.scored_on) <= 1
        if N == 60:                                   # here they remove the only gene of the best panel
            assert result.swarm.scored_on.sum() == 1 and result.swarm.best_on.sum() == 0


def test_limit_keeps_the_highest_values_and_ties_go_to_the_higher_mic_rank():
    on = np.array([True, True, False, True, True, True])
    value = np.array([0.7, 0.9, 1.0, 0.7, 0.7, 0.8])
    assert np.flatnonzero(masa.keep_highest(on, value, 3)).tolist() == [0, 1, 5]
    assert np.flatnonzero(masa.keep_highest(on, value, 4)).tolist() == [0, 1, 3, 5]
    assert masa.keep_highest(on, value, None) is on and masa.keep_highest(on, value, 5) is on


def _particle(n=200, seed=0, **settings):
    X, y = synthetic(6, 24, n, 2)
    st = {**masa.SETTINGS, **settings}
    return masa.Particle(0, n, masa.Objective(X, y, 2, st), np.random.default_rng(seed), st)


def test_forward_step_keeps_the_genes_with_the_highest_draw_probability():
    p = _particle()
    counts = np.ones(200)
    counts[100:140] = 10
    drawn = np.unique(np.random.RandomState(0).choice(200, 120, p=counts / counts.sum()))
    high, rest = [g for g in drawn if 100 <= g < 140], [g for g in drawn if not 100 <= g < 140]
    assert len(high) < 50 < len(drawn)                # the limit cuts into the genes that tie
    p.rng = np.random.RandomState(0)
    p.score = p.best = masa.Score(-1.0, 0.0, 0.0)     # so that the step is accepted
    p.elite_forward(counts)
    assert np.flatnonzero(p.on).tolist() == sorted(high + rest[:50 - len(high)])
    assert (p.pos[p.on] > 0.6).all() and (p.pos[~p.on] <= 0.6).all()


def test_first_gene_written_in_place_cannot_exceed_the_limit():
    """As released, the best panel can lose or gain its first gene after it was scored."""
    p = _particle(K_max=50)
    p.on[:] = False
    p.on[1:51] = True
    p.best_on = p.on
    p._overwrite_first(True)
    assert not p.best_on[0] and p.best_on.sum() == 50
    p.on[50] = False
    p._overwrite_first(True)
    assert p.best_on[0] and p.best_on.sum() == 50
    p._overwrite_first(False)
    assert not p.best_on[0]


# ---- the method in the runner -------------------------------------------------------------------
def test_registered_with_the_preregistered_settings():
    assert METHODS["masa_pso"].kind == "metaheuristic" and METHODS["masa_pso"].group == "exp"
    st = json.loads(json.dumps(METHODS["masa_pso"].effective_config(load_config())))["masa_pso"]
    want = {"mic_top_frac": 0.3, "block_sizes": [13, 19, 20, 21, 27], "max_iter": 100, "w": 0.8, "c": 1.49445,
            "v_max": 0.6, "threshold": 0.6, "gamma": 0.8, "distance_min_genes": 46, "exemplar_gap": 7,
            "length_gap": 5, "K_max": 50, "max_evals": 3040}
    assert {k: st[k] for k in want} == want
    obj = masa.Objective(*synthetic(1, 20, 101, 2), 2, st)
    assert masa.Swarm(obj, np.random.default_rng(0), st).lengths == [21, 41, 61, 81, 101]


def test_multiclass_fold_and_determinism():
    for sizes in ((16, 16, 16), (12, 12, 12, 12, 12), (30, 6)):
        ds = _DS(sizes)
        with _Ranked(ds):
            a, b = _fold(ds, max_evals=700), _fold(ds, max_evals=700)
            c = _fold(ds, f=2, max_evals=700)
        assert {k: v for k, v in a.items() if k != "time_s"} == {k: v for k, v in b.items() if k != "time_s"}
        assert a["selected"] != c["selected"] and a["n_evals"] == 700 and 1 <= a["n_selected"] <= 50
        assert 0 <= a["fitness"] <= 1 and a["curve"][-1] == round(a["fitness"], 6)
        json.dumps(a)
    X, y = synthetic(8, 41, 90, 5)                    # a class with one sample
    y = np.where(y == 4, 0, y)
    y[0] = 4
    assert masa.search(X, y, 5, np.random.default_rng(0), {**masa.SETTINGS, "max_evals": 400}).swarm.best.bacc <= 1


def test_the_test_fold_is_not_reachable():
    assert not [k for k in FoldContext.__dataclass_fields__ if "te" in k.split("_")]
    records = []
    for scale in (1.0, 1e4):
        ds = _DS()
        with _Ranked(ds):
            te = outer_splits(ds.y, RUN)[0][1]
            records.append(_fold(ds, X_te=scale * np.random.default_rng(5).normal(size=(te.size, ds.N)), max_evals=500))
    a, b = records
    assert all(a[k] == b[k] for k in ("selected", "fitness", "curve", "inner_cv_error", "extra"))


def test_scaling_is_fitted_on_the_training_part_only():
    ds, seen = _DS(), []
    original = masa.search

    def spy(X, *args, **kwargs):
        seen.append(X)
        return original(X, *args, **kwargs)
    with _Ranked(ds) as r, mock.patch.object(masa, "search", spy):
        tr, te = outer_splits(ds.y, RUN)[0]
        _fold(ds, X_te=np.full((te.size, ds.N), 1e6), max_evals=150)
        order = masa.load_ranking(ds.X[tr], ds.y[tr], "toy", RUN, 1, 0.3, r.dir)
    X = seen[0]
    assert X.dtype == np.float32 and X.shape == (tr.size, 210)
    assert (X.min(axis=0) == 0).all() and np.allclose(X.max(axis=0), 1)
    low, high = ds.X[tr].min(axis=0), ds.X[tr].max(axis=0)
    assert np.allclose(X, ((ds.X[tr] - low) / (high - low))[:, order], atol=1e-6)


# ---- stored MIC rankings ------------------------------------------------------------------------
def test_ranking_uses_only_the_training_part_and_orders_ties_by_gene():
    ds = _DS()
    with _Ranked(ds) as r:
        for f, (tr, _) in enumerate(outer_splits(ds.y, RUN), start=1):
            order = masa.load_ranking(ds.X[tr], ds.y[tr], "toy", RUN, f, 0.3, r.dir)
            with mock.patch.object(ranks, "_minepy", lambda: _FakeMINE):
                mic = ranks.mic_scores(masa.scale_training(ds.X[tr]), ds.y[tr])
            assert np.unique(mic).size < 100          # many ties
            assert order.tolist() == sorted(range(ds.N), key=lambda j: (-mic[j], j))[:210]


def test_rnaseq_ranking_uses_the_filtered_genes_of_the_fold():
    ds = _DS(rnaseq=True)
    ds.X = np.abs(ds.X) * 3 * (ds.X != 0)
    with _Ranked(ds):
        rec = _fold(ds, max_evals=200)
    assert rec["n_genes_fold"] < ds.N and rec["extra"]["search_dim"] == int(0.3 * rec["n_genes_fold"])
    assert not any(j % 7 == 0 for j in rec["selected"])


def test_a_ranking_that_does_not_match_is_refused():
    ds = _DS()
    tr, _ = outer_splits(ds.y, RUN)[0]
    X, y = ds.X[tr], ds.y[tr]
    with _Ranked(ds) as r:
        def load(X=X, y=y, dataset="toy", q=RUN, f=1, frac=0.3):
            return masa.load_ranking(X, y, dataset, q, f, frac, r.dir)
        assert load().size == 210
        assert load(X=X * (1 + 1e-15)).size == 210    # another last bit is not another dataset
        other = "other training data"
        _refused(lambda: load(f=2), other)
        _refused(lambda: load(X=X[::-1], y=y[::-1]), other)
        _refused(lambda: load(X=X[:, ::-1]), other)
        _refused(lambda: load(X=X[:, :-1]), other)
        _refused(lambda: load(X=X + 1e-3 * (np.arange(ds.N) == 4)), other)
        _refused(lambda: load(y=np.roll(y, 1)), other)
        with mock.patch.dict(masa.DATASET_SHA256, toy="0" * 64):
            _refused(load, other)
        _refused(lambda: load(q=1), "missing", "make_mic_ranks.py --datasets toy --runs 1")
        _refused(lambda: load(f=6), "no fold 6")
        _refused(lambda: load(frac=0.7), "0.7")
        r.path.rename(r.path.with_name("run_01.npz"))
        _refused(lambda: load(q=1), "the file is for")
        blob = r.path.with_name("run_01.npz").read_bytes()
        for damaged in (blob[: len(blob) // 2], b"", b"not a ranking"):
            r.path.write_bytes(damaged)
            _refused(load, "damaged")
        r.path.unlink()
        _refused(lambda: _fold(ds), "missing")        # the runner stops with the same message


def test_check_mode_works_without_minepy():
    ds = _DS()
    with _Ranked(ds) as r, mock.patch.object(ranks, "_dataset", lambda name: ds):
        assert ranks.check("toy", RUN, r.dir) is None and "missing" in ranks.check("toy", 1, r.dir)
        ds.X[0, 0] += 1
        assert "other training data" in ranks.check("toy", RUN, r.dir)


def test_stored_colon_ranking_fits_the_registered_data():
    if not dataset_path("colon", DATA_DIR).exists():
        raise unittest.SkipTest("colon is not downloaded")
    ds = load_dataset("colon", auto_download=False)
    for f, (tr, _) in enumerate(outer_splits(ds.y, RUN), start=1):
        assert masa.load_ranking(ds.X[tr], ds.y[tr], "colon", RUN, f, 0.3).size == 600


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and isinstance(fn, types.FunctionType):
            try:
                fn()
            except unittest.SkipTest as exc:
                print("skipped", name, exc)
                continue
            print("ok", name)
