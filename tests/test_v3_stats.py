"""Offline tests of the campaign v3 analysis (PREREGISTRATION_v3.md, sections 6-9) on synthetic logs.
Run:  python -m tests.test_v3_stats"""
from __future__ import annotations

import contextlib
import io
import itertools
import json
import math
import tempfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm, rankdata, t as student_t, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from analysis import confirmatory, g2_gate, gene_stability, generalisation_gap, plots, progress, reclassify, stats
from analysis.campaign import CampaignError, Values, load_campaign, missing_runs
from analysis.inference import (cliffs_delta, exact_wilcoxon, friedman_vs_control, holm_with_missing,
                                nadeau_bengio)
from analysis.logs import LogError, load_logs, per_run_values
from analysis.machines import MachineMap, os_family
from analysis.metrics import balanced_accuracy
from analysis.output import OutputError, safe_out_dir
from analysis.prereg import (MICROARRAY, NEW_DATASETS, OLD_DATASETS, REF_OF, RNASEQ, SHA256, families, g2_outcome,
                             mutation_claim, repair_claims, run_family)
from common.config import RESULTS_DIR, ROOT, load_config
from common.cv import outer_splits
from common.knn import knn_predict, zscore_stats
from common.provenance import preregistration_commit as _preregistration_commit
from experiments.methods import METHODS

preregistration_commit = lru_cache(maxsize=None)(_preregistration_commit)

N_GENES, N_TEST, K_OUT = 200, 40, 5
CLI_RUNS = 30


# ---- synthetic logs -----------------------------------------------------------------------------
def _environment(cpus=8, platform="Linux-6.8.0-1-generic-x86_64-with-glibc2.39", **extra) -> dict:
    return {"cpu_count": cpus, "platform": platform, "git_commit": preregistration_commit(), "git_dirty": False,
            **extra}


@lru_cache(maxsize=None)
def _settings(method: str, campaign: str) -> str:
    """config, effective_config and kwargs of a run log, as JSON."""
    cfg = load_config(ROOT / "configs" / ("v3.json" if campaign == "v3" else "default.json"))
    spec = METHODS[method]
    return json.dumps({"config": cfg, "effective_config": spec.effective_config(cfg), "kwargs": spec.kwargs})


def _panel(f: int, size: int, shared: int) -> list[int]:
    """``shared`` genes common to all folds and ``size - shared`` genes that belong to fold f only."""
    return list(range(shared)) + list(range(50 + 20 * f, 50 + 20 * f + size - shared))


def _fold(f: int, errors: int, size: int, shared: int, lasso: bool) -> dict:
    half = N_TEST // 2
    y = [0] * half + [1] * half
    pred = [1] * errors + y[errors:]
    ba = 1.0 - errors / N_TEST
    sel = _panel(f, size, shared)
    rec = {"fold": f, "n_train": 4 * N_TEST, "n_test": N_TEST, "time_s": 1.0, "test_acc": ba, "test_bacc": ba,
           "n_selected": len(sel), "selected": sel}
    if lasso:
        return {**rec, "test_acc_knn": ba, "test_bacc_knn": ba,
                "path": {"size": [0, 5, 30], "test_acc": [0.5, ba, 1.0], "test_acc_knn": [0.5, ba, 1.0],
                         "test_bacc": [0.5, ba, 1.0], "test_bacc_knn": [0.5, ba, 1.0]}}
    return {**rec, "y_test": y, "y_pred": pred, "fitness": 0.1, "inner_cv_error": 0.0, "inner_bal_error": 0.05,
            "extra": {"repair_calls": 10, "repair_acted": 4}}


def _log(dataset: str, method: str, q: int, errors=4, size=10, shared=5, campaign="v3", **env) -> dict:
    return {"dataset": dataset, "method": method, "label": method, "kind": "metaheuristic", "run": q,
            "K_out": K_OUT, "n_genes": N_GENES, "dataset_sha256": SHA256.get(dataset, f"sha-{dataset}"),
            "folds": [_fold(f, errors, size, shared, method == "lasso") for f in range(1, K_OUT + 1)],
            **json.loads(_settings(method, campaign)),
            "environment": _environment(**env)}


def _write(root: Path, log: dict, name: str | None = None) -> Path:
    p = root / log["dataset"] / log["method"] / (name or f"run_{log['run']:02d}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(log), encoding="utf-8")
    return p


# method -> (test errors of 40, panel size, genes shared by all folds)
GOOD = {"srbpso_v3a": (2, 10, 9), "mrmr": (6, 12, 4), "lasso": (8, 12, 4), "sahu2026_v3": (6, 12, 4)}


def _write_campaign(root: Path, spec: dict, datasets=MICROARRAY, runs=range(1, CLI_RUNS + 1)) -> None:
    for d, (m, (errors, size, shared)), q in itertools.product(datasets, spec.items(), runs):
        _write(root, _log(d, m, q, errors, size, shared))


def _g1_file(root: Path, decision="GO-A") -> Path:
    p = root / "g1.json"
    p.write_text(json.dumps({"decision": decision, "runs": [31, 32, 33, 34, 35]}), encoding="utf-8")
    return p


def _call(main, *args) -> tuple[int, str, str]:
    """(exit status, stdout, stderr) of a command line; argparse exits are caught."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = main([str(a) for a in args])
        except SystemExit as exc:
            code = exc.code
    return code, out.getvalue(), err.getvalue()


@contextlib.contextmanager
def _tmp():
    with tempfile.TemporaryDirectory() as tmp:
        yield Path(tmp)


def _raises(exc, fn, *args, text="", **kw):
    try:
        fn(*args, **kw)
    except exc as e:
        assert text in str(e), str(e)
        return
    raise AssertionError(f"{exc.__name__} was not raised")


# ---- exact Wilcoxon, non-inferiority, Holm (section 7) --------------------------------------------
def test_exact_wilcoxon_preregistered_table():
    """The attainable p-values printed in section 7."""
    for n, p in ((7, 0.015625), (8, 0.0078125), (10, 0.001953125), (3, 0.25)):
        assert exact_wilcoxon(range(1, n + 1)).p == p
    for rank_sum, p in ((2, 0.0059), (3, 0.0098), (4, 0.0137), (8, 0.0488)):
        d = [-x if x == rank_sum else x for x in range(1, 11)]
        assert round(exact_wilcoxon(d).p, 4) == p
    assert exact_wilcoxon([-1, 2, 3, 4, 5, 6, 7]).p == 0.03125


def _brute_force(d) -> float:
    r = rankdata(np.abs(d))
    w = np.array([sum(r[i] for i in range(len(d)) if s[i]) for s in itertools.product((0, 1), repeat=len(d))])
    plus = sum(r[i] for i in range(len(d)) if d[i] > 0)
    return min(1.0, 2 * float(np.mean(w <= min(plus, r.sum() - plus))))


def test_exact_wilcoxon_ties_match_enumeration():
    rng = np.random.default_rng(0)
    for _ in range(20):
        d = rng.integers(1, 5, 8) * rng.choice([-1, 1], 8)
        assert math.isclose(exact_wilcoxon(d).p, _brute_force(d), abs_tol=1e-15)


def test_exact_wilcoxon_matches_scipy_without_ties():
    d = np.random.default_rng(1).normal(size=10)
    assert math.isclose(exact_wilcoxon(d).p, wilcoxon(d, method="exact").pvalue, abs_tol=1e-12)


def test_exact_wilcoxon_zeros_rounding_and_direction():
    r = exact_wilcoxon([1e-12, 0.0, 0.1 + 0.2 - 0.3, 1, 2, 3])
    assert (r.n_zero, r.n_used, r.p, r.direction) == (3, 3, 0.25, "higher")
    r = exact_wilcoxon([0.0] * 10)
    assert (r.p, r.direction, r.n_zero) == (1.0, "none", 10)
    assert exact_wilcoxon([-1, -2]).direction == "lower"
    assert exact_wilcoxon([0.3, 0.1 + 0.2, -0.3]).w_plus == 4.0         # equal after rounding: tied ranks
    _raises(ValueError, exact_wilcoxon, [1.0, math.nan])


def test_non_inferiority_is_one_sided_with_margin():
    assert exact_wilcoxon([-0.01] * 10, margin=0.02, alternative="greater").p == 1 / 1024
    assert exact_wilcoxon([-0.03] * 10, margin=0.02, alternative="greater").p == 1.0
    r = exact_wilcoxon([-0.02] * 10, margin=0.02, alternative="greater")  # exactly on the margin
    assert (r.p, r.n_zero) == (1.0, 10)


def test_holm_counts_missing_tests_with_p_one():
    assert holm_with_missing([0.01, 0.02, 0.03]) == [0.03, 0.04, 0.04]
    adj = holm_with_missing([0.02, None, None])
    assert adj[0] == 0.06 and adj[1:] == [None, None]


# ---- descriptive statistics ------------------------------------------------------------------------
def test_nadeau_bengio_hand_worked():
    d = np.array([1.0, 2.0, 3.0, 4.0])
    r = nadeau_bengio(d, [0.25] * 4)
    want = 2.5 / math.sqrt((0.25 + 0.25) * (5 / 3))
    assert math.isclose(r["t"], want) and r["df"] == 3
    assert math.isclose(r["p"], 2 * student_t.sf(want, 3))
    assert nadeau_bengio([0.0] * 5, [0.25] * 5)["p"] == 1.0


def test_cliffs_delta():
    assert cliffs_delta([2, 3, 4], [0, 1, 1]) == (1.0, 1.0, 1.0)
    delta, lo, hi = cliffs_delta(np.arange(30), np.arange(30))
    assert delta == 0.0 and lo <= 0 <= hi
    assert cliffs_delta(np.arange(30), np.arange(30) + 1) == cliffs_delta(np.arange(30), np.arange(30) + 1)
    assert cliffs_delta([1, 2], [2, 2])[0] == -0.5


def test_friedman_vs_control():
    X = np.array([[3.0, 2.0, 1.0]] * 6)
    r = friedman_vs_control(X, 0)
    assert r["avg_ranks"] == [1.0, 2.0, 3.0]
    se = math.sqrt(3 * 4 / (6 * 6))
    p = [2 * norm.sf(1 / se), 2 * norm.sf(2 / se)]
    assert np.allclose(r["z"][1:], [1 / se, 2 / se]) and np.allclose(r["p_control"][1:], p)
    assert np.allclose(r["p_control_holm"][1:], [max(p[0], 2 * p[1]), 2 * p[1]])
    assert math.isnan(r["p_control"][0])


# ---- pre-registered families (section 7) ---------------------------------------------------------------
def test_family_sizes_and_members():
    fam = families("GO-A")
    assert {k: len(v) for k, v in fam.items()} == {
        "G2 BA": 3, "G2 stability": 3, "G2 size": 3, "G2 BA non-inferiority": 3, "Study 2": 8,
        "Study 3a svm_linear": 5, "Study 3a rf": 5, "Study 3b": 6, "Study 4 K=20": 6, "Study 4 K=10": 6,
        "Mutation": 4, "Study 5": 4}
    assert [t.second for t in fam["G2 BA"]] == ["mrmr", "lasso_matched_knn", "sahu2026_v3"]
    assert [t.second for t in fam["G2 stability"]] == ["mrmr", "lasso_cv_knn", "sahu2026_v3"]
    assert [t.second for t in fam["G2 size"]] == ["mrmr", "lasso_matched_knn", "sahu2026_v3"]
    assert {(t.first, t.second) for t in fam["Study 2"]} == {
        ("srbpso_ipk", "srbpso"), ("srbpso_ip", "srbpso"), ("srbpso_ipx", "srbpso"), ("srbpso_ipx", "srbpso_ipx_ctl")}
    assert {t.second for t in fam["Study 3a rf"]} == {"random_search", "f500_bpso", "mrmr", "sahu2026", "lasso_cv"}
    assert {t.second for t in fam["Study 4 K=20"]} == {f"srbpso_v3a_K20u_{s}" for s in ("V4", "rt", "soft")}
    assert all(t.margin == 0.02 and t.first.endswith("_V5") for t in fam["Mutation"])


def test_reference_follows_the_pilot_decision():
    assert REF_OF == {"GO-A": "srbpso_v3a", "GO-B": "srbpso_v3b", "NO-GO": "srbpso_ipk"}
    nogo = families("NO-GO")
    assert [t.second for t in nogo["G2 BA"]] == ["mrmr", "lasso_matched_knn", "sahu2026"]
    assert nogo["Study 4 K=10"][0].first == "srbpso_ipk_K10u"
    _raises(ValueError, families, "maybe")


def _value(table: dict, default=0.5):
    """Value function: table {(method, metric): offset}; datasets differ by a small distinct amount."""
    def value(dataset, row, metric):
        off = table.get((row, metric), 0.0)
        return None if off is None else default + off * (1 + 0.01 * MICROARRAY.index(dataset))
    return value


def test_missing_value_makes_a_test_na_but_it_counts():
    tests = families("GO-A")["G2 BA"]
    table = {("srbpso_v3a", "bacc"): 0.1}
    full = run_family(tests, _value(table), MICROARRAY)
    assert all(math.isclose(r["p_holm"], 3 / 512) and r["significant"] for r in full)
    part = run_family(tests, _value({**table, ("sahu2026_v3", "bacc"): None}), MICROARRAY)
    assert part[2]["p"] is None and part[2]["status"].startswith("n/a") and not part[2]["significant"]
    assert math.isclose(part[0]["p_holm"], 3 / 512)                   # the family still has 3 members


def _g2(decision="GO-A", **offsets):
    """G2 outcome for offsets of REF, given as bacc=, stab=, size= (applied against all comparators)."""
    ref = REF_OF[decision]
    table = {(ref, k): v for k, v in offsets.items()}
    results = {k: run_family(t, _value(table), MICROARRAY) for k, t in families(decision).items() if k.startswith("G2")}
    return g2_outcome(results, decision)["outcome"]


def test_g2_outcomes():
    assert _g2(bacc=0.1, stab=0.1) == "P"
    assert _g2(bacc=0.1) == "F"                                       # stability not shown
    assert _g2(bacc=-0.01, stab=0.1) == "Q"                           # non-inferior and more stable
    assert _g2(bacc=-0.01, size=-0.1) == "Q"                          # non-inferior and smaller
    assert _g2(bacc=-0.05, stab=0.1) == "F"
    assert _g2(bacc=0.1, stab=-0.1) == "F"
    assert _g2("NO-GO", bacc=0.1, stab=0.1) == "F"
    assert _g2(bacc=0.1, stab=None) == "F"                            # a required test cannot be computed


def test_g2_pass_does_not_need_the_swarm_method():
    ref = "srbpso_v3a"
    table = {(ref, "bacc"): 0.1, (ref, "stab"): 0.1, ("sahu2026_v3", "bacc"): 0.2, ("sahu2026_v3", "stab"): 0.2}
    res = {k: run_family(t, _value(table), MICROARRAY) for k, t in families("GO-A").items() if k.startswith("G2")}
    assert g2_outcome(res, "GO-A")["outcome"] == "P"
    table[(ref, "bacc")], table[("lasso_matched_knn", "bacc")] = 0.1, 0.1
    res = {k: run_family(t, _value(table), MICROARRAY) for k, t in families("GO-A").items() if k.startswith("G2")}
    assert g2_outcome(res, "GO-A")["outcome"] == "F"


def _claims(**offsets):
    """Repair claims for offsets full=, V4=, rt= given as (BA, stability)."""
    base = "srbpso_v3a_K20u"
    table = {}
    for arm, (ba, stab) in offsets.items():
        name = base if arm == "full" else f"{base}_{arm}"
        table |= {(name, "bacc"): ba, (name, "stab"): stab}
    r = repair_claims(run_family(families("GO-A")["Study 4 K=20"], _value(table), MICROARRAY))
    return r["hard_cardinality_repair"]["holds"], r["mrmr_operator"]["holds"]


def test_repair_claims():
    assert _claims(full=(0.1, 0.0)) == (True, True)                   # better than all on BA
    assert _claims(full=(0.1, 0.0), V4=(0.1, 0.0)) == (True, False)   # no better than relevance only
    assert _claims(full=(0.1, 0.0), rt=(0.0, 0.1)) == (False, False)  # better on BA, worse on stability
    assert _claims(full=(0.1, 0.0), rt=(0.1, 0.0)) == (False, False)  # second claim needs the first
    assert _claims() == (False, False)


def test_mutation_claim_needs_all_four():
    tests = families("GO-A")["Mutation"]
    ok = run_family(tests, _value({(t.first, t.metric): -0.01 for t in tests}), MICROARRAY)
    assert mutation_claim(ok)["holds"]
    bad = run_family(tests, _value({(tests[0].first, tests[0].metric): -0.05}), MICROARRAY)
    assert not mutation_claim(bad)["holds"]


def test_rnaseq_is_never_in_an_across_dataset_test():
    assert len(MICROARRAY) == 10 and not set(RNASEQ) & set(MICROARRAY)
    assert MICROARRAY == OLD_DATASETS + NEW_DATASETS
    _raises(ValueError, run_family, families("GO-A")["G2 BA"], _value({}), (*MICROARRAY, "TCGA_STAD"), text="RNA-seq")


# ---- loading ---------------------------------------------------------------------------------------------
def test_several_log_folders_and_duplicates():
    with _tmp() as tmp:
        _write(tmp / "a", _log("colon", "mrmr", 1))
        _write(tmp / "b", _log("colon", "mrmr", 2))
        logs = load_logs([tmp / "a", tmp / "b"])
        assert sorted(logs[("colon", "mrmr")]) == [1, 2]
        _write(tmp / "b", _log("colon", "mrmr", 1))
        _raises(LogError, load_logs, [tmp / "a", tmp / "b"], text="duplicate")
        _raises(LogError, load_logs, [tmp / "a", tmp / "a"], text="duplicate")
        _write(tmp / "a", _log("colon", "mrmr", 1), "run_1.json")
        _raises(LogError, load_logs, tmp / "a", text="duplicate")
        _raises(LogError, load_logs, tmp / "nothing", text="does not exist")


def test_misplaced_and_damaged_logs_are_refused():
    with _tmp() as tmp:
        p = _write(tmp, _log("colon", "mrmr", 1))
        (tmp / "lung" / "mrmr").mkdir(parents=True)
        (tmp / "lung" / "mrmr" / "run_01.json").write_text(p.read_text())
        _raises(LogError, load_logs, tmp, text="lung")
    with _tmp() as tmp:
        _write(tmp, _log("colon", "mrmr", 1)).write_text("{")
        _raises(LogError, load_logs, tmp, text="run_01.json")


def _damage(change) -> str:
    """Error message of the strict loader for one damaged fold or log."""
    with _tmp() as tmp:
        log = _log("colon", "mrmr", 1)
        change(log)
        _write(tmp, log, "run_01.json")
        try:
            load_campaign([tmp], [("colon", "mrmr")])
        except CampaignError as exc:
            return str(exc)
    return ""


def test_strict_loader_checks_every_run():
    assert _damage(lambda g: None) == ""
    assert "folds" in _damage(lambda g: g["folds"].pop())
    assert "test_bacc" in _damage(lambda g: g["folds"][0].update(test_bacc=0.123))
    assert "test_bacc" in _damage(lambda g: g["folds"][0].update(test_bacc=None))
    assert "n_selected" in _damage(lambda g: g["folds"][0].update(n_selected=3))
    assert "dataset_sha256" in _damage(lambda g: g.update(dataset_sha256="other"))
    assert "outside 1-30" in _damage(lambda g: g.update(run=31))


def test_strict_loader_needs_the_same_test_folds():
    with _tmp() as tmp:
        _write(tmp, _log("colon", "mrmr", 1))
        other = _log("colon", "sahu2026", 1)
        for fr in other["folds"]:
            fr["y_test"], fr["y_pred"] = fr["y_test"][::-1], fr["y_pred"][::-1]
        _write(tmp, other)
        _raises(CampaignError, load_campaign, [tmp], [("colon", "mrmr"), ("colon", "sahu2026")], text="y_test")


def test_new_arm_must_come_from_the_v3_configuration():
    with _tmp() as tmp:
        _write(tmp, _log("colon", "srbpso_v3a", 1, campaign="v2"))
        _raises(CampaignError, load_campaign, [tmp], [("colon", "srbpso_v3a")], text="campaign")


def test_values_need_all_thirty_runs_and_defined_stability():
    logs = {("colon", "mrmr"): {q: _log("colon", "mrmr", q) for q in range(1, 31)}}
    assert math.isclose(Values(logs, ("colon",), "srbpso_v3a")("colon", "mrmr", "bacc"), 0.9)
    logs[("colon", "mrmr")][7]["folds"] = [_fold(f, 4, 0, 0, False) for f in range(1, 6)]
    v = Values(logs, ("colon",), "srbpso_v3a")
    assert v("colon", "mrmr", "stab") is None and v("colon", "mrmr", "bacc") is not None
    del logs[("colon", "mrmr")][7]
    assert Values(logs, ("colon",), "srbpso_v3a")("colon", "mrmr", "bacc") is None
    assert missing_runs(logs, [("colon", "mrmr"), ("lung", "mrmr")]) == {("colon", "mrmr"): [7],
                                                                      ("lung", "mrmr"): list(range(1, 31))}


def test_lasso_matched_follows_the_reference_size():
    logs = {("colon", "lasso"): {q: _log("colon", "lasso", q, errors=8) for q in range(1, 31)},
            ("colon", "srbpso_v3a"): {q: _log("colon", "srbpso_v3a", q, size=10) for q in range(1, 31)}}
    v = Values(logs, ("colon",), "srbpso_v3a")
    assert v("colon", "lasso_matched_knn", "size") == 5.0
    assert math.isclose(v("colon", "lasso_matched_knn", "bacc"), 0.8)
    assert v("colon", "lasso_matched_knn", "stab") is None and v("colon", "lasso_cv_knn", "stab") is not None


# ---- machines (run times) ---------------------------------------------------------------------------------
def _times(envs: list[dict], machines=None) -> list[bool]:
    logs = {("colon", "mrmr"): {q: _log("colon", "mrmr", q, **e) for q, e in enumerate(envs, 1)}}
    rows = per_run_values(logs, "colon", None, machines=machines)["mrmr"]
    return [not math.isnan(rows[q]["time"]) for q in sorted(rows)]


def test_kernel_update_keeps_times_and_other_laptops_are_left_out():
    new = {"platform": "Linux-6.8.0-999-generic-x86_64-with-glibc2.40"}
    assert _times([{}, {}, new]) == [True, True, True]
    assert _times([{}, {}, {"cpus": 4}]) == [True, True, False]
    assert _times([{}, {}, {"platform": "Windows-11-10.0.26300-SP0"}]) == [True, True, False]
    assert [os_family(p) for p in ("Linux-6", "Windows-11-1", "macOS-15", "Darwin-24", None)] == \
        ["Linux", "Windows", "macOS", "macOS", "unknown"]


def test_recorded_machine_label_separates_equal_laptops():
    a, b = {"machine_label": "kaku"}, {"machine_label": "other"}
    assert _times([a, a, b]) == [True, True, False]
    assert _times([a, a, {}]) == [True, True, False]                 # never guessed ...
    m = MachineMap([{"label": "i5", "cpu_count": 8, "os": "Linux", "aliases": ["kaku"]}])
    assert _times([a, a, {}], m) == [True, True, True]               # ... but an explicit mapping joins them
    _raises(ValueError, MachineMap, [{"label": "x", "cpu_count": 8, "os": "Linux"},
                                     {"label": "y", "cpu_count": 8, "os": "Linux"}])


def test_shipped_machine_map_is_valid():
    m = MachineMap.read(Path(stats.__file__).parent / "machines.json")
    assert m.identify(_log("colon", "mrmr", 1, cpus=4)) == "i3-1115G4"


# ---- output guard ---------------------------------------------------------------------------------------------
def test_frozen_folders_are_refused_by_every_script():
    for name in ("logs", "tables", "figures", "logs_v2", "tables_v2", "figures_v2"):
        _raises(OutputError, safe_out_dir, RESULTS_DIR / name, text="frozen")
        _raises(OutputError, safe_out_dir, RESULTS_DIR / name / "sub", text="frozen")
    _raises(OutputError, safe_out_dir, RESULTS_DIR, text="frozen")
    with _tmp() as tmp:
        (tmp / "link").symlink_to(RESULTS_DIR / "tables")
        _raises(OutputError, safe_out_dir, tmp / "link", text="frozen")
        _raises(OutputError, safe_out_dir, tmp / "logs", [tmp / "logs"], text="log folder")
        frozen = RESULTS_DIR / "tables"
        for main, extra in ((stats.main, []), (plots.main, []), (gene_stability.main, []),
                            (generalisation_gap.main, []), (reclassify.main, ["--classifiers", "knn3"]),
                            (confirmatory.main, ["--g1-json", _g1_file(tmp)])):
            _write(tmp / "in", _log("colon", "srbpso", 1))
            before = sorted((p.name, p.stat().st_mtime_ns) for p in frozen.iterdir())
            code, _, err = _call(main, "--log-dir", tmp / "in", "--out-dir", frozen, *extra)
            assert code == 2 and "frozen" in err, (main.__module__, code, err)
            assert before == sorted((p.name, p.stat().st_mtime_ns) for p in frozen.iterdir())


def test_directories_are_required_and_help_writes_nothing():
    for main in (stats.main, plots.main, gene_stability.main, generalisation_gap.main, reclassify.main,
                 confirmatory.main):
        code, _, err = _call(main)
        assert code == 2 and "--out-dir" in err and "--log-dir" in err, main.__module__
        assert _call(main, "--help")[0] == 0


# ---- gene_stability and generalisation_gap ------------------------------------------------------------------------
def test_generalisation_gap_uses_balanced_errors():
    with _tmp() as tmp:
        for q in (1, 2):
            _write(tmp / "in", _log("colon", "srbpso_v3a", q))
            v2 = _log("colon", "srbpso", q, campaign="v2")
            for fr in v2["folds"]:
                del fr["inner_bal_error"]
            _write(tmp / "in", v2)
        code, _, err = _call(generalisation_gap.main, "--log-dir", tmp / "in", "--out-dir", tmp / "out",
                             "--methods", "srbpso_v3a", "srbpso")
        assert code == 0, err
        rows = {r["method"]: r for r in stats.read_csv(tmp / "out" / "generalisation_gap.csv")}
        assert math.isclose(float(rows["srbpso_v3a"]["gap"]), 0.05) and math.isclose(float(rows["srbpso"]["gap"]), 0.1)
        assert rows["srbpso_v3a"]["inner_error_from"] == "inner_bal_error"
        bad = _log("colon", "srbpso_v3a", 1)
        for fr in bad["folds"]:
            del fr["inner_bal_error"]                                 # its inner_cv_error is a Brier score
        _write(tmp / "in", bad)
        assert _call(generalisation_gap.main, "--log-dir", tmp / "in", "--out-dir", tmp / "out",
                     "--methods", "srbpso_v3a")[0] == 2


def test_gene_stability_writes_only_to_out_dir():
    with _tmp() as tmp:
        for q in (1, 2):
            _write(tmp / "in", _log("colon", "srbpso", q))
        code, _, err = _call(gene_stability.main, "--log-dir", tmp / "in", "--out-dir", tmp / "out")
        assert code == 0, err
        (row,) = stats.read_csv(tmp / "out" / "gene_stability.csv")
        assert row["folds"] == "10" and float(row["mean_size"]) == 10.0


# ---- G2 command line -------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _g2_logs(spec=GOOD, decision="GO-A"):
    with _tmp() as tmp:
        _write_campaign(tmp / "v3", spec)
        yield tmp, ["--log-dir", tmp / "v3", "--g1-json", _g1_file(tmp, decision), "--out", tmp / "g2.json"]


def test_g2_command_line_passes_and_never_overwrites():
    with _g2_logs() as (tmp, args):
        code, out, err = _call(g2_gate.main, *args)
        assert code == 0, err
        assert out.splitlines()[-1] == "P"
        saved = json.loads((tmp / "g2.json").read_text())
        assert saved["outcome"] == "P" and saved["ref"] == "srbpso_v3a"
        code, out, err = _call(g2_gate.main, *args)
        assert code == 2 and "not overwritten" in err and out == ""


def test_g2_refuses_incomplete_data():
    with _g2_logs() as (tmp, args):
        (tmp / "v3" / "lung" / "mrmr" / "run_07.json").unlink()
        code, out, err = _call(g2_gate.main, *args)
        assert code == 2 and out == "" and not (tmp / "g2.json").exists()
        assert "lung/mrmr" in err and "7" in err
        # after a failure that cannot be repaired, section 7 applies: test n/a, p = 1, outcome F
        code, out, err = _call(g2_gate.main, *args, "--accept-missing", "disk failure")
        assert code == 0 and out.splitlines()[-1] == "F" and "n/a" in out
        assert json.loads((tmp / "g2.json").read_text())["accepted_missing"]["reason"] == "disk failure"


def test_g2_refuses_pilot_runs_and_a_bad_pilot_file():
    with _g2_logs() as (tmp, args):
        extra = _write(tmp / "v3", _log("colon", "mrmr", 31))
        code, out, err = _call(g2_gate.main, *args)
        assert code == 2 and out == "" and "outside 1-30" in err
        extra.unlink()
        (tmp / "g1.json").write_text(json.dumps({"decision": "YES"}))
        assert _call(g2_gate.main, *args)[0] == 2


def test_g2_is_f_after_no_go_but_is_still_computed():
    spec = {"srbpso_ipk": GOOD["srbpso_v3a"], "mrmr": GOOD["mrmr"], "lasso": GOOD["lasso"],
            "sahu2026": GOOD["sahu2026_v3"]}
    with _g2_logs(spec, "NO-GO") as (tmp, args):
        code, out, err = _call(g2_gate.main, *args)
        assert code == 0 and out.splitlines()[-1] == "F", err
        assert sum(t["significant"] for t in json.loads((tmp / "g2.json").read_text())["tests"]) >= 4


# ---- confirmatory report -----------------------------------------------------------------------------------------------
def test_confirmatory_report_end_to_end():
    arms = {f"srbpso_v3a_K{K}u{s}": (4, 10, 5) for K in (10, 20) for s in ("", "_V4", "_rt", "_soft", "_V5")}
    arms["srbpso_v3a_K10u_soft"] = (4, 15, 5)
    with _tmp() as tmp:
        _write_campaign(tmp / "v3", {**GOOD, **arms})
        base = ["--log-dir", tmp / "v3", "--g1-json", _g1_file(tmp)]
        code, out, err = _call(confirmatory.main, *base, "--out-dir", tmp / "out", "--sections", "g2", "study4",
                               "mutation")
        assert code == 0, err
        tests = stats.read_csv(tmp / "out" / "tests.csv")
        assert len(tests) == 12 + 12 + 4
        sens = stats.read_csv(tmp / "out" / "sensitivity.csv")
        assert {r["n_datasets"] for r in sens} == {"8"} and len(sens) == 12
        means = stats.read_csv(tmp / "out" / "new_dataset_means.csv")
        assert {r["method"] for r in means} >= {"srbpso_v3a", "lasso_matched_knn"} and "p" not in means[0]
        claims = json.loads((tmp / "out" / "claims.json").read_text())
        assert claims["g2"]["outcome"] == "P" and claims["repair"]["hard_cardinality_repair"]["holds"] is False
        assert claims["mutation"]["holds"] is True
        soft = [r for r in stats.read_csv(tmp / "out" / "arms.csv") if r["method"] == "srbpso_v3a_K10u_soft"]
        assert {r["share_above_K"] for r in soft} == {"1.0"}
        text = (tmp / "out" / "stats_v3_summary.md").read_text()
        assert "outcome: **P**" in text and "not met" in text
        code, out, err = _call(confirmatory.main, *base, "--out-dir", tmp / "all", "--sections", "study2")
        assert code == 2 and "srbpso_ipk" in err and not (tmp / "all").exists()
        code, out, err = _call(confirmatory.main, *base, "--out-dir", tmp / "all")
        assert code == 2 and "--reclass-dir" in err
        code, out, err = _call(confirmatory.main, *base, "--out-dir", tmp / "out", "--sections", "g2")
        assert code == 2 and "not overwritten" in err


def test_descriptive_tables_use_the_two_fixed_row_sets():
    rows = {m: _log("x", m, 1) for m in ("srbpso_v3a", "random_search", "f500_bpso", "mrmr", "sahu2026", "lasso")}
    old_only = ("bpso", "bgwo", "elastic_net")
    logs = {}
    for i, d in enumerate(MICROARRAY):
        for j, m in enumerate([*rows, *(old_only if d in OLD_DATASETS else ())]):
            logs[(d, m)] = {q: _log(d, m, q, errors=1 + (i * j + q) % 6) for q in range(1, 31)}
            if m == "elastic_net":
                for log in logs[(d, m)].values():
                    for fr in log["folds"]:
                        fr["test_acc_knn"], fr["test_bacc_knn"] = fr["test_acc"], fr["test_bacc"]
    values = Values(logs, MICROARRAY, "srbpso_v3a")
    sets = confirmatory.friedman_tables(values, "srbpso_v3a")
    assert {(r["n"], r["k"]) for r in sets} == {(7, 13), (10, 9)}
    desc = confirmatory.descriptive_rows(values, "srbpso_v3a", ("colon", "TOX_171"), n_boot=50)
    assert sum(r["dataset"] == "colon" for r in desc) == 12 and sum(r["dataset"] == "TOX_171" for r in desc) == 8
    assert all(r["J"] == 150 for r in desc)


# ---- stats.py with a new reference -------------------------------------------------------------------------------------------
def test_stats_reference_replaces_the_srbpso_row_without_fitness_tests():
    with _tmp() as tmp:
        for q in range(1, 7):
            for m, e in (("srbpso_v3a", 2), ("srbpso", 6), ("mrmr", 5), ("random_search", 7), ("srbpso_ip", 3)):
                _write(tmp / "a", _log("colon", m, q, errors=e + q % 2))
        _write(tmp / "b", _log("colon", "sahu2026", 1))
        _write(tmp / "a", _log("colon", "mrmr", 31))                   # a pilot run never enters
        code, _, err = _call(stats.main, "--ref", "srbpso_v3a", "--log-dir", tmp / "a", tmp / "b",
                             "--out-dir", tmp / "out")
        assert code == 0, err
        comp = stats.read_csv(tmp / "out" / "comparison.csv")
        assert {r["method"] for r in comp} == {"srbpso_v3a", "mrmr", "random_search", "sahu2026"}
        assert all(not r.get("p_F") and r["gap_pp"] in ("", "nan") for r in comp)
        assert {r["runs"] for r in comp if r["method"] == "mrmr"} == {"6"}
        assert not (tmp / "out" / "ablation.csv").exists()
        assert (tmp / "out" / "wtl_size.csv").exists() and (tmp / "out" / "wtl_stab.csv").exists()


def test_win_tie_loss_totals_leave_out_the_rnaseq_cohorts():
    comp = [{"dataset": d, "method": "mrmr", "label": "mRMR", "wtl_bacc": "+"} for d in ("colon", "TCGA_STAD")]
    (row,) = stats.wtl_table(comp, "srbpso", not_counted=RNASEQ)
    assert row["TCGA_STAD"] == "+" and row["W/T/L"] == "1/0/0"


def test_plots_compare_curves_of_one_objective_only():
    with _tmp() as tmp:
        for q, (m, alpha) in itertools.product((1, 2), (("srbpso_v3a", 0.9), ("random_search_v3", 0.9), ("bpso", 0.99))):
            log = _log("colon", m, q)
            log["effective_config"] = {"fitness": {"alpha": alpha}, "cv": {}}
            for fr in log["folds"]:
                fr["curve"], fr["size_curve"] = [0.3, 0.2, 0.1], [9, 8, 7]
            _write(tmp / "in", log)
        code, _, err = _call(plots.main, "--ref", "srbpso_v3a", "--log-dir", tmp / "in", "--out-dir", tmp / "fig")
        assert code == 0, err
        text = (tmp / "fig" / "convergence.svg").read_text()
        assert "SR-BPSO v3-A" in text and "Random Search (v3" in text and ">BPSO<" not in text
        assert ">bpso<" in (tmp / "fig" / "box_bacc.svg").read_text()      # the baseline keeps its v2 objective


# ---- reclassification (section 9, Study 3a) ------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _toy():
    rng = np.random.default_rng(3)
    y = np.repeat([0, 1, 2], 12)
    X = rng.normal(size=(36, N_GENES)) * 5 + 100
    X[:, 0] += 8 * y
    X[:, 1] -= 9 * (y == 2)
    return SimpleNamespace(name="colon", X=X, y=y, C=3, N=N_GENES, sha256=SHA256["colon"])


def _toy_log(method="mrmr", q=2, empty_fold=None) -> dict:
    ds, log = _toy(), _log("colon", method, q)
    for fr, (tr, te) in zip(log["folds"], outer_splits(ds.y, q, 5)):
        idx = [] if fr["fold"] == empty_fold else [0, 1, 10 + fr["fold"]]
        pred = (knn_predict(ds.X[tr][:, idx], ds.y[tr], ds.X[te][:, idx], 3, 3) if idx
                else np.full(len(te), np.bincount(ds.y[tr]).argmax()))
        fr.update(selected=idx, n_selected=len(idx), y_test=ds.y[te].tolist(), y_pred=pred.tolist(),
                  test_bacc=balanced_accuracy(ds.y[te], pred), n_train=len(tr), n_test=len(te))
    return log


def test_reclassify_matches_the_preregistered_classifiers():
    ds, log = _toy(), _toy_log()
    out = reclassify.reclassify_run(log, ds, ("knn3", "svm_linear", "rf"))
    for fr, rec, (tr, te) in zip(log["folds"], out["folds"], outer_splits(ds.y, 2, 5)):
        idx = fr["selected"]
        mu, sd = zscore_stats(ds.X[tr][:, idx])
        A, B = (ds.X[tr][:, idx] - mu) / sd, (ds.X[te][:, idx] - mu) / sd
        svm = SVC(kernel="linear", C=1).fit(A, ds.y[tr]).predict(B)
        rf = RandomForestClassifier(n_estimators=500, random_state=200 + fr["fold"]).fit(A, ds.y[tr]).predict(B)
        assert rec["y_pred"]["svm_linear"] == svm.tolist() and rec["y_pred"]["rf"] == rf.tolist()
        assert rec["bacc"]["knn3"] == fr["test_bacc"]
        assert rec["bacc"]["rf"] == balanced_accuracy(ds.y[te], rf)


def test_reclassify_refuses_a_log_it_cannot_reproduce():
    log = _toy_log()
    fr = log["folds"][1]                                               # consistent with itself, not with the data
    fr["y_pred"] = [(p + 1) % 3 for p in fr["y_pred"]]
    fr["test_bacc"] = balanced_accuracy(fr["y_test"], fr["y_pred"])
    _raises(reclassify.ReclassifyError, reclassify.reclassify_run, log, _toy(), ("svm_linear",), text="3-NN")
    _raises(reclassify.ReclassifyError, reclassify.reclassify_run, {**_toy_log(), "dataset_sha256": "x"}, _toy(),
            ("svm_linear",), text="data file")


def test_reclassify_accepts_a_difference_only_at_an_exact_distance_tie():
    A = np.array([[0.0], [1.0], [2.0], [-2.0], [9.0]])                # third and fourth neighbour of 0 are tied
    assert reclassify.differs_only_at_ties(A, np.array([[0.0]]), np.array([0]), np.array([1]), 3)
    assert not reclassify.differs_only_at_ties(A, np.array([[0.4]]), np.array([0]), np.array([1]), 3)
    assert reclassify.differs_only_at_ties(A, np.array([[0.4]]), np.array([1]), np.array([1]), 3)
    assert not reclassify.differs_only_at_ties(A[:3], np.array([[0.0]]), np.array([0]), np.array([1]), 3)


def test_reclassify_empty_panel_predicts_the_training_majority():
    out = reclassify.reclassify_run(_toy_log(empty_fold=2), _toy(), ("svm_linear", "rf"))
    assert len(set(out["folds"][1]["y_pred"]["rf"])) == 1


def test_reclassify_command_line_resumes_and_feeds_study_3a():
    with _tmp() as tmp:
        _write(tmp / "in", _toy_log())
        original = reclassify.load_dataset
        reclassify.load_dataset = lambda name: _toy()
        try:
            args = ["--log-dir", tmp / "in", "--out-dir", tmp / "out", "--classifiers", "svm_linear", "--jobs", 1]
            code, out, err = _call(reclassify.main, *args)
            assert code == 0 and "1 task" in out, err
            assert "0 task" in _call(reclassify.main, *args)[1]
        finally:
            reclassify.load_dataset = original
        rows = stats.read_csv(tmp / "out" / "reclassified.csv")
        assert len(rows) == 5 and {r["classifier"] for r in rows} == {"svm_linear"}
        logs = load_logs(tmp / "in")
        got = reclassify.load_reclassified(tmp / "out", logs)
        assert set(got) == {("colon", "mrmr", "svm_linear")}
        logs[("colon", "mrmr")][2]["folds"][0]["selected"] = [5, 6, 7]
        _raises(reclassify.ReclassifyError, reclassify.load_reclassified, tmp / "out", logs, text="panel")


def test_reclassified_values_reach_the_family():
    logs = {("colon", "lasso"): {q: _log("colon", "lasso", q) for q in range(1, 31)}}
    v = Values(logs, ("colon",), "srbpso_v3a", {("colon", "lasso", "rf"): {q: 0.7 for q in range(1, 31)}})
    assert math.isclose(v("colon", "lasso_cv", "bacc_rf"), 0.7) and v("colon", "lasso_cv", "bacc_svm_linear") is None


# ---- progress tool --------------------------------------------------------------------------------------------------------------
def test_progress_reports_missing_and_corrupt_files():
    with _tmp() as tmp:
        for q in (1, 2, 3):
            for m in ("mrmr", "sahu2026"):
                _write(tmp, _log("colon", m, q))
        args = ["--log-dir", tmp, "--datasets", "colon", "--methods", "mrmr", "sahu2026", "--runs", "1-3"]
        code, out, _ = _call(progress.main, *args)
        assert code == 0 and "3/3" in out and "COMPLETE" in out
        (tmp / "colon" / "mrmr" / "run_02.json").unlink()
        (tmp / "colon" / "sahu2026" / "run_03.json").write_text('{"dataset": ')
        code, out, _ = _call(progress.main, *args)
        assert code == 1 and "2/3" in out and "INCOMPLETE" in out
        assert "missing" in out and "run_02.json" in out and "corrupt" in out and "run_03.json" in out


def test_progress_checks_content_and_groups():
    with _tmp() as tmp:
        log = _log("colon", "mrmr", 1)
        log["folds"].pop()
        _write(tmp, log)
        code, out, _ = _call(progress.main, "--log-dir", tmp, "--datasets", "colon", "--methods", "mrmr", "--runs", "1")
        assert code == 1 and "folds" in out
        code, out, _ = _call(progress.main, "--log-dir", tmp, "--datasets", "colon", "--methods", "main", "--runs", "1")
        assert code == 1 and "bgwo" in out and "srbpso_V1" not in out
        code, _, err = _call(progress.main, "--log-dir", tmp, "--datasets", "colon", "--methods", "no_such_method")
        assert code == 2 and "no_such_method" in err


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
